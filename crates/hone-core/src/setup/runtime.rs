use std::path::{Path, PathBuf};

use crate::config::TrainerBackend;

/// Manages isolated toolchains under `<work_dir>/venvs` and `<work_dir>/bin`.
#[derive(Debug, Clone)]
pub struct RuntimeManager {
    work_dir: PathBuf,
}

impl RuntimeManager {
    /// Creates a runtime manager rooted at `work_dir` (typically `.hone`).
    pub fn new(work_dir: impl Into<PathBuf>) -> Self {
        Self {
            work_dir: work_dir.into(),
        }
    }

    pub fn work_dir(&self) -> &Path {
        &self.work_dir
    }

    pub fn venvs_dir(&self) -> PathBuf {
        self.work_dir.join("venvs")
    }

    pub fn bin_dir(&self) -> PathBuf {
        self.work_dir.join("bin")
    }

    pub fn src_dir(&self, name: &str) -> PathBuf {
        self.work_dir.join("src").join(name)
    }

    pub fn venv_dir(&self, name: &str) -> PathBuf {
        self.venvs_dir().join(name)
    }

    pub fn venv_marker(&self, name: &str) -> PathBuf {
        self.venv_dir(name).join(".installed")
    }

    pub fn is_venv_installed(&self, name: &str) -> bool {
        self.venv_python(name).is_file() && self.venv_marker(name).is_file()
    }

    pub fn venv_python(&self, name: &str) -> PathBuf {
        self.venv_bin_dir(name).join(exe_name("python"))
    }

    pub fn venv_tool(&self, venv_name: &str, tool: &str) -> PathBuf {
        self.venv_bin_dir(venv_name).join(exe_name(tool))
    }

    pub fn native_bin(&self, tool: &str) -> PathBuf {
        self.bin_dir().join(exe_name(tool))
    }

    /// Resolves `(python_bin, tool_bin)` for a concrete trainer backend when installed locally.
    pub fn resolve_trainer_bins(
        &self,
        backend: TrainerBackend,
    ) -> (Option<PathBuf>, Option<PathBuf>) {
        match backend {
            TrainerBackend::Soup => (
                existing_file(self.venv_python("soup")),
                existing_file(self.venv_tool("soup", "soup")),
            ),
            TrainerBackend::Unsloth => (existing_file(self.venv_python("unsloth")), None),
            TrainerBackend::Lorasmith => (None, existing_file(self.native_bin("lorasmith"))),
            TrainerBackend::MlxLmLora => (existing_file(self.venv_python("mlx_lm_lora")), None),
            TrainerBackend::Oumi => (
                existing_file(self.venv_python("oumi")),
                existing_file(self.venv_tool("oumi", "oumi")),
            ),
            TrainerBackend::Verl => (existing_file(self.venv_python("verl")), None),
            TrainerBackend::Auto | TrainerBackend::External | TrainerBackend::Mock => (None, None),
        }
    }

    /// Resolves an isolated engine binary/python under `work_dir` when present.
    pub fn resolve_engine_bin(&self, engine_name: &str, default_program: &Path) -> Option<PathBuf> {
        match engine_name {
            "mlx" => existing_file(self.venv_python("mlx")),
            "exllamav3" => existing_file(self.venv_tool("exllamav3", "tabbyapi"))
                .or_else(|| existing_file(self.native_bin("tabbyapi"))),
            _ => {
                let file_name = default_program.file_name()?.to_str()?;
                existing_file(self.native_bin(file_name))
            }
        }
    }

    /// Builds `uv` arguments to create the named virtual environment.
    pub fn uv_create_venv_args(&self, name: &str) -> Vec<String> {
        vec![
            "venv".to_string(),
            "--allow-existing".to_string(),
            self.venv_dir(name).to_string_lossy().into_owned(),
        ]
    }

    /// Builds `uv` arguments to install `packages` into the named virtual environment.
    pub fn uv_pip_install_args(&self, name: &str, packages: &[&str]) -> Vec<String> {
        let mut args = vec![
            "pip".to_string(),
            "install".to_string(),
            "--python".to_string(),
            self.venv_python(name).to_string_lossy().into_owned(),
        ];
        args.extend(packages.iter().map(|pkg| (*pkg).to_string()));
        args
    }

    fn venv_bin_dir(&self, name: &str) -> PathBuf {
        #[cfg(windows)]
        {
            self.venv_dir(name).join("Scripts")
        }
        #[cfg(not(windows))]
        {
            self.venv_dir(name).join("bin")
        }
    }
}

/// Searches `PATH` in pure Rust for `binary`.
pub fn find_on_path(binary: &str) -> Option<PathBuf> {
    if binary.is_empty() {
        return None;
    }
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
        #[cfg(windows)]
        if !binary.to_ascii_lowercase().ends_with(".exe") {
            let exe_candidate = dir.join(format!("{binary}.exe"));
            if exe_candidate.is_file() {
                return Some(exe_candidate);
            }
        }
    }
    None
}

fn existing_file(path: PathBuf) -> Option<PathBuf> {
    path.is_file().then_some(path)
}

fn exe_name(tool: &str) -> String {
    #[cfg(windows)]
    {
        if tool.to_ascii_lowercase().ends_with(".exe") {
            tool.to_string()
        } else {
            format!("{tool}.exe")
        }
    }
    #[cfg(not(windows))]
    {
        tool.to_string()
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;

    fn touch(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, b"bin").unwrap();
    }

    #[test]
    fn layout_paths_match_platform_conventions() {
        let work = PathBuf::from(".hone");
        let rt = RuntimeManager::new(&work);

        assert_eq!(rt.work_dir(), work.as_path());
        assert_eq!(rt.venvs_dir(), work.join("venvs"));
        assert_eq!(rt.bin_dir(), work.join("bin"));

        #[cfg(windows)]
        {
            assert_eq!(
                rt.venv_python("soup"),
                work.join("venvs/soup/Scripts/python.exe")
            );
            assert_eq!(
                rt.venv_tool("oumi", "oumi"),
                work.join("venvs/oumi/Scripts/oumi.exe")
            );
            assert_eq!(
                rt.native_bin("llama-server"),
                work.join("bin/llama-server.exe")
            );
        }
        #[cfg(not(windows))]
        {
            assert_eq!(rt.venv_python("soup"), work.join("venvs/soup/bin/python"));
            assert_eq!(
                rt.venv_tool("oumi", "oumi"),
                work.join("venvs/oumi/bin/oumi")
            );
            assert_eq!(rt.native_bin("llama-server"), work.join("bin/llama-server"));
        }

        assert_eq!(
            rt.uv_create_venv_args("unsloth"),
            vec![
                "venv".to_string(),
                "--allow-existing".to_string(),
                work.join("venvs/unsloth").to_string_lossy().into_owned()
            ]
        );
        assert_eq!(
            rt.uv_pip_install_args("unsloth", &["unsloth", "trl"]),
            vec![
                "pip".to_string(),
                "install".to_string(),
                "--python".to_string(),
                rt.venv_python("unsloth").to_string_lossy().into_owned(),
                "unsloth".to_string(),
                "trl".to_string(),
            ]
        );
    }

    #[test]
    fn resolve_trainer_bins_requires_existing_files() {
        let dir = tempdir().unwrap();
        let hone_dir = dir.path().join(".hone");
        let rt = RuntimeManager::new(&hone_dir);

        assert_eq!(rt.resolve_trainer_bins(TrainerBackend::Soup), (None, None));
        assert_eq!(
            rt.resolve_trainer_bins(TrainerBackend::Lorasmith),
            (None, None)
        );
        assert_eq!(rt.resolve_trainer_bins(TrainerBackend::Auto), (None, None));
        assert_eq!(
            rt.resolve_trainer_bins(TrainerBackend::External),
            (None, None)
        );
        assert_eq!(rt.resolve_trainer_bins(TrainerBackend::Mock), (None, None));

        let soup_py = rt.venv_python("soup");
        let soup_tool = rt.venv_tool("soup", "soup");
        touch(&soup_py);
        touch(&soup_tool);
        assert_eq!(
            rt.resolve_trainer_bins(TrainerBackend::Soup),
            (Some(soup_py), Some(soup_tool))
        );

        let lorasmith = rt.native_bin("lorasmith");
        touch(&lorasmith);
        assert_eq!(
            rt.resolve_trainer_bins(TrainerBackend::Lorasmith),
            (None, Some(lorasmith))
        );
    }

    #[test]
    fn resolve_engine_bin_resolves_native_and_venv_engines() {
        let dir = tempdir().unwrap();
        let hone_dir = dir.path().join(".hone");
        let rt = RuntimeManager::new(&hone_dir);

        assert_eq!(
            rt.resolve_engine_bin("llama_cpp", Path::new("llama-server")),
            None
        );
        assert_eq!(rt.resolve_engine_bin("mlx", Path::new("python3")), None);

        let llama_bin = rt.native_bin("llama-server");
        let strata_bin = rt.native_bin("rustingstrata");
        let mlx_py = rt.venv_python("mlx");
        touch(&llama_bin);
        touch(&strata_bin);
        touch(&mlx_py);

        assert_eq!(
            rt.resolve_engine_bin("llama_cpp", Path::new("/usr/bin/llama-server")),
            Some(llama_bin)
        );
        assert_eq!(
            rt.resolve_engine_bin("strata", Path::new("rustingstrata")),
            Some(strata_bin)
        );
        assert_eq!(
            rt.resolve_engine_bin("mlx", Path::new("python3")),
            Some(mlx_py)
        );
    }
}
