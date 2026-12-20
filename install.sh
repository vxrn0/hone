#!/bin/sh
set -eu

REPO="vxrn0/hone"
BIN="hone"
INSTALL_DIR="${HONE_INSTALL_DIR:-$HOME/.local/bin}"

fail() {
  echo "error: $*" >&2
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || fail "missing required command: $1"
}

detect_target() {
  os="$(uname -s)"
  arch="$(uname -m)"

  case "$os" in
    Linux) os_triple="unknown-linux-gnu" ;;
    Darwin) os_triple="apple-darwin" ;;
    *) fail "unsupported OS: $os" ;;
  esac

  case "$arch" in
    x86_64 | amd64) arch_triple="x86_64" ;;
    aarch64 | arm64) arch_triple="aarch64" ;;
    *) fail "unsupported architecture: $arch" ;;
  esac

  echo "${arch_triple}-${os_triple}"
}

resolve_version() {
  if [ -n "${HONE_VERSION:-}" ]; then
    case "$HONE_VERSION" in
      v*) echo "$HONE_VERSION" ;;
      *) echo "v$HONE_VERSION" ;;
    esac
    return
  fi

  # Prefer latest stable release; fall back to newest pre-release (e.g. beta).
  tag=""
  if resp="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null)"; then
    tag="$(printf '%s\n' "$resp" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  fi

  if [ -z "$tag" ]; then
    resp="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases?per_page=1")" \
      || fail "failed to query GitHub releases for ${REPO}"
    tag="$(printf '%s\n' "$resp" | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  fi

  [ -n "$tag" ] || fail "could not determine latest release tag for ${REPO}"
  echo "$tag"
}

verify_sha256() {
  sums_file="$1"
  archive_name="$2"
  archive_path="$3"

  expected="$(awk -v f="$archive_name" '$2 == f || $2 == "*" f { print $1; exit }' "$sums_file")"
  [ -n "$expected" ] || fail "checksum entry not found for ${archive_name}"

  if command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$archive_path" | awk '{ print $1 }')"
  elif command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$archive_path" | awk '{ print $1 }')"
  else
    fail "missing sha256sum or shasum for checksum verification"
  fi

  [ "$expected" = "$actual" ] || fail "checksum mismatch for ${archive_name}"
}

main() {
  need_cmd curl
  need_cmd tar
  need_cmd awk
  need_cmd sed
  need_cmd mktemp

  target="$(detect_target)"
  version="$(resolve_version)"
  archive="${BIN}-${version}-${target}.tar.gz"
  base_url="https://github.com/${REPO}/releases/download/${version}"

  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT INT TERM

  echo "Installing ${BIN} ${version} (${target})..."
  curl -fsSL "${base_url}/${archive}" -o "${tmp_dir}/${archive}" \
    || fail "failed to download ${base_url}/${archive}"
  curl -fsSL "${base_url}/SHA256SUMS.txt" -o "${tmp_dir}/SHA256SUMS.txt" \
    || fail "failed to download ${base_url}/SHA256SUMS.txt"

  verify_sha256 "${tmp_dir}/SHA256SUMS.txt" "$archive" "${tmp_dir}/${archive}"

  tar -xzf "${tmp_dir}/${archive}" -C "$tmp_dir"
  src_bin="${tmp_dir}/${BIN}-${version}-${target}/${BIN}"
  [ -f "$src_bin" ] || fail "binary not found in archive: ${src_bin}"

  mkdir -p "$INSTALL_DIR"
  install_path="${INSTALL_DIR}/${BIN}"
  cp "$src_bin" "$install_path"
  chmod +x "$install_path"

  echo "Installed $("${install_path}" --version) to ${install_path}"

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
      echo ""
      echo "Add ${INSTALL_DIR} to your PATH to run '${BIN}' directly:"
      echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
      ;;
  esac
}

main "$@"
