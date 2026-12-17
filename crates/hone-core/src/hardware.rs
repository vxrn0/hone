use std::process::Command;

use serde::{Deserialize, Serialize};

use crate::config::{AutoBudgetMb, HardwareConfig, InferenceBackendKind, TrainerBackend};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceleratorKind {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDevice {
    pub name: String,
    pub vendor: GpuVendor,
    pub total_vram_mb: u64,
    pub free_vram_mb: Option<u64>,
    pub arch: Option<String>,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_cores: usize,
    pub total_ram_mb: u64,
    pub available_ram_mb: u64,
    pub gpus: Vec<GpuDevice>,
    pub accelerator: AcceleratorKind,
    pub is_blackwell: bool,
    pub is_strix_halo: bool,
    pub is_apple_silicon: bool,
}

impl HardwareProfile {
    /// Builds a `HardwareProfile` from pre-probed system components.
    pub fn from_components(
        os: &str,
        arch: &str,
        cpu_cores: usize,
        total_ram_mb: u64,
        available_ram_mb: u64,
        mut gpus: Vec<GpuDevice>,
        has_vulkan: bool,
    ) -> Self {
        let is_apple_silicon = os == "macos" && arch == "aarch64";
        if is_apple_silicon && gpus.is_empty() {
            gpus.push(GpuDevice {
                name: "Apple Silicon GPU".to_string(),
                vendor: GpuVendor::Apple,
                total_vram_mb: (total_ram_mb * 75) / 100,
                free_vram_mb: None,
                arch: Some("apple_silicon".to_string()),
                unified_memory: true,
            });
        }

        let is_blackwell = gpus.iter().any(|g| {
            g.vendor == GpuVendor::Nvidia
                && g.arch.as_deref().is_some_and(|a| a.starts_with("sm_12"))
        });
        let is_strix_halo = gpus.iter().any(|g| {
            g.vendor == GpuVendor::Amd
                && g.arch
                    .as_deref()
                    .is_some_and(|a| a.eq_ignore_ascii_case("gfx1151"))
        });

        let accelerator = if is_apple_silicon {
            AcceleratorKind::Metal
        } else if gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia) {
            AcceleratorKind::Cuda
        } else if gpus.iter().any(|g| g.vendor == GpuVendor::Amd) {
            AcceleratorKind::Rocm
        } else if has_vulkan {
            AcceleratorKind::Vulkan
        } else {
            AcceleratorKind::Cpu
        };

        Self {
            os: os.to_string(),
            arch: arch.to_string(),
            cpu_cores,
            total_ram_mb,
            available_ram_mb,
            gpus,
            accelerator,
            is_blackwell,
            is_strix_halo,
            is_apple_silicon,
        }
    }

    pub fn recommended_vram_budget_mb(&self, cfg: &HardwareConfig) -> u64 {
        match cfg.vram_budget_mb {
            AutoBudgetMb::Fixed(mb) => mb,
            AutoBudgetMb::Auto => match self.gpus.first() {
                Some(primary) if primary.unified_memory => (self.total_ram_mb * 70) / 100,
                Some(primary) => (primary.total_vram_mb * 85) / 100,
                None => 0,
            },
        }
    }

    pub fn recommended_ram_budget_mb(&self, cfg: &HardwareConfig) -> u64 {
        match cfg.ram_budget_mb {
            AutoBudgetMb::Fixed(mb) => mb,
            AutoBudgetMb::Auto => {
                let base = if self.available_ram_mb > 0 {
                    self.available_ram_mb
                } else {
                    self.total_ram_mb
                };
                (base * 75) / 100
            }
        }
    }

    pub fn recommend_inference_backend(&self) -> InferenceBackendKind {
        if self.is_apple_silicon {
            InferenceBackendKind::Mlx
        } else if self.is_strix_halo {
            InferenceBackendKind::Halogen
        } else if self.is_blackwell {
            InferenceBackendKind::Basalt
        } else {
            InferenceBackendKind::LlamaCpp
        }
    }

    pub fn recommend_trainer_backend(&self) -> TrainerBackend {
        if self.is_apple_silicon {
            TrainerBackend::MlxLmLora
        } else if matches!(
            self.accelerator,
            AcceleratorKind::Cuda | AcceleratorKind::Rocm
        ) {
            TrainerBackend::Soup
        } else {
            TrainerBackend::Lorasmith
        }
    }
}

/// Parses Linux `/proc/meminfo` text into `(total_mb, available_mb)`.
pub fn parse_proc_meminfo(content: &str) -> (u64, u64) {
    let mut total_kb: Option<u64> = None;
    let mut available_kb: Option<u64> = None;
    let mut free_kb: Option<u64> = None;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let value = rest
            .split_whitespace()
            .next()
            .and_then(|num| num.parse::<u64>().ok());
        match key.trim() {
            "MemTotal" => total_kb = value,
            "MemAvailable" => available_kb = value,
            "MemFree" => free_kb = value,
            _ => {}
        }
    }

    let total_mb = total_kb.unwrap_or(0) / 1024;
    let available_mb = available_kb
        .or(free_kb)
        .map(|kb| kb / 1024)
        .unwrap_or(total_mb);
    (total_mb, available_mb)
}

/// Parses `nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(output: &str) -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    for line in output.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(total_vram_mb) = cols[1].parse::<u64>() else {
            continue;
        };
        let free_vram_mb = cols[2].parse::<u64>().ok();
        let arch = cols.get(3).and_then(|cap| parse_compute_cap(cap));
        devices.push(GpuDevice {
            name: cols[0].to_string(),
            vendor: GpuVendor::Nvidia,
            total_vram_mb,
            free_vram_mb,
            arch,
            unified_memory: false,
        });
    }
    devices
}

fn parse_compute_cap(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() || raw.contains("N/A") {
        return None;
    }
    let (major, minor) = raw.split_once('.')?;
    let major: u32 = major.trim().parse().ok()?;
    let minor: u32 = minor.trim().parse().ok()?;
    Some(format!("sm_{major}{minor}"))
}

/// Parses `rocminfo` output into AMD GPU device entries.
pub fn parse_rocminfo(output: &str) -> Vec<GpuDevice> {
    #[derive(Default)]
    struct AgentAcc {
        name: Option<String>,
        marketing_name: Option<String>,
        is_gpu: bool,
        in_global_pool: bool,
        max_global_kb: u64,
    }

    fn flush_agent(acc: AgentAcc, out: &mut Vec<GpuDevice>) {
        if !acc.is_gpu {
            return;
        }
        let arch = acc.name.filter(|s| !s.is_empty());
        let marketing = acc.marketing_name.filter(|s| !s.is_empty());
        let display_name = marketing
            .clone()
            .or_else(|| arch.clone())
            .unwrap_or_else(|| "AMD GPU".to_string());
        let unified_memory = arch
            .as_deref()
            .is_some_and(|a| a.to_ascii_lowercase().contains("gfx1151"))
            || marketing.as_deref().is_some_and(|m| {
                let lower = m.to_ascii_lowercase();
                lower.contains("strix halo") || lower.contains("radeon 8060s")
            });

        out.push(GpuDevice {
            name: display_name,
            vendor: GpuVendor::Amd,
            total_vram_mb: acc.max_global_kb / 1024,
            free_vram_mb: None,
            arch,
            unified_memory,
        });
    }

    let mut devices = Vec::new();
    let mut current: Option<AgentAcc> = None;

    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.starts_with("Agent ")
            && line["Agent ".len()..]
                .trim_start()
                .starts_with(|c: char| c.is_ascii_digit())
        {
            if let Some(prev) = current.take() {
                flush_agent(prev, &mut devices);
            }
            current = Some(AgentAcc::default());
            continue;
        }

        let Some(agent) = current.as_mut() else {
            continue;
        };
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let val = val.trim();
        match key.trim() {
            "Name" if agent.name.is_none() => agent.name = Some(val.to_string()),
            "Marketing Name" => agent.marketing_name = Some(val.to_string()),
            "Device Type" => agent.is_gpu = val.eq_ignore_ascii_case("GPU"),
            "Segment" => agent.in_global_pool = val.contains("GLOBAL"),
            "Size" if agent.in_global_pool => {
                if let Some(kb) = parse_kb_size(val) {
                    agent.max_global_kb = agent.max_global_kb.max(kb);
                }
            }
            _ => {}
        }
    }

    if let Some(last) = current {
        flush_agent(last, &mut devices);
    }
    devices
}

fn parse_kb_size(val: &str) -> Option<u64> {
    let digits: String = val.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u64>().ok()
}

/// Probes host CPU, RAM, and GPU/accelerator capabilities.
pub fn detect_hardware() -> HardwareProfile {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (total_ram_mb, available_ram_mb) = probe_system_ram(os);

    let mut gpus = probe_nvidia_gpus();
    gpus.extend(probe_amd_gpus());

    let is_apple_silicon = os == "macos" && arch == "aarch64";
    let has_vulkan = if gpus.is_empty() && !is_apple_silicon {
        probe_vulkan()
    } else {
        false
    };

    HardwareProfile::from_components(
        os,
        arch,
        cpu_cores,
        total_ram_mb,
        available_ram_mb,
        gpus,
        has_vulkan,
    )
}

fn probe_system_ram(os: &str) -> (u64, u64) {
    match os {
        "linux" => std::fs::read_to_string("/proc/meminfo")
            .map(|s| parse_proc_meminfo(&s))
            .unwrap_or((0, 0)),
        "macos" => run_stdout("sysctl", &["-n", "hw.memsize"])
            .and_then(|out| out.trim().parse::<u64>().ok())
            .map(|bytes| {
                let mb = bytes / (1024 * 1024);
                (mb, mb)
            })
            .unwrap_or((0, 0)),
        _ => (0, 0),
    }
}

fn probe_nvidia_gpus() -> Vec<GpuDevice> {
    run_stdout(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ],
    )
    .map(|out| parse_nvidia_smi_csv(&out))
    .unwrap_or_default()
}

fn probe_amd_gpus() -> Vec<GpuDevice> {
    run_stdout("rocminfo", &[])
        .map(|out| parse_rocminfo(&out))
        .unwrap_or_default()
}

fn probe_vulkan() -> bool {
    run_stdout("vulkaninfo", &["--summary"]).is_some_and(|out| !out.trim().is_empty())
}

fn run_stdout(bin: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(bin).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    String::from_utf8(output.stdout).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_meminfo_with_available_and_fallback() {
        let full = "MemTotal:       65536000 kB\nMemFree:        10485760 kB\nMemAvailable:   32768000 kB\n";
        assert_eq!(parse_proc_meminfo(full), (64000, 32000));

        let no_avail = "MemTotal:       16777216 kB\nMemFree:         8388608 kB\n";
        assert_eq!(parse_proc_meminfo(no_avail), (16384, 8192));

        let only_total = "MemTotal:        8388608 kB\n";
        assert_eq!(parse_proc_meminfo(only_total), (8192, 8192));
    }

    #[test]
    fn parses_nvidia_smi_ada_and_blackwell() {
        let csv = "\
NVIDIA GeForce RTX 4090, 24564, 22000, 8.9
NVIDIA RTX PRO 6000 Blackwell, 97887, 96000, 12.0
NVIDIA GB10, 122880, [N/A], 12.1
";
        let gpus = parse_nvidia_smi_csv(csv);
        assert_eq!(gpus.len(), 3);
        assert_eq!(gpus[0].arch.as_deref(), Some("sm_89"));
        assert_eq!(gpus[0].free_vram_mb, Some(22000));
        assert_eq!(gpus[1].arch.as_deref(), Some("sm_120"));
        assert_eq!(gpus[1].total_vram_mb, 97887);
        assert_eq!(gpus[2].arch.as_deref(), Some("sm_121"));
        assert_eq!(gpus[2].free_vram_mb, None);
    }

    #[test]
    fn parses_rocminfo_strix_halo() {
        let raw = "\
*******
Agent 1
*******
  Name:                    AMD Ryzen AI Max+ 395
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1151
  Marketing Name:          AMD Radeon 8060S Graphics
  Device Type:             GPU
  Pool Info:
    Pool 1
      Segment:                 GLOBAL; FLAGS: COARSE GRAINED
      Size:                    100663296(0x6000000) KB
    Pool 2
      Segment:                 GROUP
      Size:                    64 KB
";
        let gpus = parse_rocminfo(raw);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].name, "AMD Radeon 8060S Graphics");
        assert_eq!(gpus[0].vendor, GpuVendor::Amd);
        assert_eq!(gpus[0].arch.as_deref(), Some("gfx1151"));
        assert_eq!(gpus[0].total_vram_mb, 98304);
        assert!(gpus[0].unified_memory);
    }

    #[test]
    fn profiles_and_recommendations_across_targets() {
        let auto_cfg = HardwareConfig::default();

        // Blackwell
        let blackwell = HardwareProfile::from_components(
            "linux",
            "x86_64",
            16,
            65536,
            50000,
            parse_nvidia_smi_csv("NVIDIA GeForce RTX 5090, 32607, 31000, 12.0"),
            false,
        );
        assert!(blackwell.is_blackwell);
        assert_eq!(blackwell.accelerator, AcceleratorKind::Cuda);
        assert_eq!(
            blackwell.recommend_inference_backend(),
            InferenceBackendKind::Basalt
        );
        assert_eq!(blackwell.recommend_trainer_backend(), TrainerBackend::Soup);
        assert_eq!(
            blackwell.recommended_vram_budget_mb(&auto_cfg),
            (32607 * 85) / 100
        );
        assert_eq!(
            blackwell.recommended_ram_budget_mb(&auto_cfg),
            (50000 * 75) / 100
        );

        // Strix Halo
        let strix = HardwareProfile::from_components(
            "linux",
            "x86_64",
            16,
            131072,
            120000,
            vec![GpuDevice {
                name: "AMD Radeon 8060S".to_string(),
                vendor: GpuVendor::Amd,
                total_vram_mb: 98304,
                free_vram_mb: None,
                arch: Some("gfx1151".to_string()),
                unified_memory: true,
            }],
            false,
        );
        assert!(strix.is_strix_halo);
        assert_eq!(strix.accelerator, AcceleratorKind::Rocm);
        assert_eq!(
            strix.recommend_inference_backend(),
            InferenceBackendKind::Halogen
        );
        assert_eq!(strix.recommend_trainer_backend(), TrainerBackend::Soup);
        assert_eq!(
            strix.recommended_vram_budget_mb(&auto_cfg),
            (131072 * 70) / 100
        );

        // Apple Silicon
        let mac =
            HardwareProfile::from_components("macos", "aarch64", 12, 65536, 65536, vec![], false);
        assert!(mac.is_apple_silicon);
        assert_eq!(mac.accelerator, AcceleratorKind::Metal);
        assert_eq!(mac.gpus.len(), 1);
        assert_eq!(mac.gpus[0].arch.as_deref(), Some("apple_silicon"));
        assert_eq!(mac.recommend_inference_backend(), InferenceBackendKind::Mlx);
        assert_eq!(mac.recommend_trainer_backend(), TrainerBackend::MlxLmLora);
        assert_eq!(
            mac.recommended_vram_budget_mb(&auto_cfg),
            (65536 * 70) / 100
        );

        // Vulkan and CPU-only + Fixed budget override
        let vulkan =
            HardwareProfile::from_components("linux", "x86_64", 8, 32768, 24000, vec![], true);
        assert_eq!(vulkan.accelerator, AcceleratorKind::Vulkan);
        assert_eq!(
            vulkan.recommend_inference_backend(),
            InferenceBackendKind::LlamaCpp
        );
        assert_eq!(
            vulkan.recommend_trainer_backend(),
            TrainerBackend::Lorasmith
        );
        assert_eq!(vulkan.recommended_vram_budget_mb(&auto_cfg), 0);

        let cpu = HardwareProfile::from_components("linux", "x86_64", 4, 16384, 0, vec![], false);
        assert_eq!(cpu.accelerator, AcceleratorKind::Cpu);
        let fixed_cfg = HardwareConfig {
            vram_budget_mb: AutoBudgetMb::Fixed(4096),
            ram_budget_mb: AutoBudgetMb::Fixed(8192),
            ..HardwareConfig::default()
        };
        assert_eq!(cpu.recommended_vram_budget_mb(&fixed_cfg), 4096);
        assert_eq!(cpu.recommended_ram_budget_mb(&fixed_cfg), 8192);
        assert_eq!(cpu.recommended_ram_budget_mb(&auto_cfg), (16384 * 75) / 100);
    }
}
