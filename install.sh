#!/usr/bin/env bash
# Install zgpu straight from GitHub, no clone needed (Linux / macOS / WSL):
#
#   curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash
#
# Options (after `bash -s --` when piping):  --ref <branch|tag>  --no-colab  --extras drive,keyring
# Env: ZGPU_REF, ZGPU_REPO, ZGPU_PREFIX (venv location when neither uv nor pipx is installed)
# To update later: `zgpu update` (or re-run the same command).
set -euo pipefail

REPO_URL="${ZGPU_REPO:-https://github.com/joshungpv/Zero-gpu-trainer}"
REF="${ZGPU_REF:-main}"
EXTRAS="keyring"
WITH_COLAB=1

while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --no-colab) WITH_COLAB=0; shift ;;
    --extras) EXTRAS="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

say() { printf '\033[1m[zgpu]\033[0m %s\n' "$*"; }
die() { printf '\033[31m[zgpu] %s\033[0m\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Linux|Darwin) ;;
  *) die "Use WSL on Windows (the Google Colab CLI runs on Linux/macOS only), or install.ps1 for zgpu alone." ;;
esac

SPEC="zero-gpu-trainer${EXTRAS:+[$EXTRAS]} @ git+${REPO_URL}@${REF}"

py_ok() {  # $1 = python, $2 = minimum minor version
  "$1" -c "import sys; sys.exit(0 if sys.version_info >= (3, $2) else 1)" 2>/dev/null
}
find_python() {  # $1 = minimum minor version
  for p in python3.14 python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && py_ok "$p" "$1"; then command -v "$p"; return 0; fi
  done
  return 1
}

if command -v uv >/dev/null 2>&1; then
  say "Installing zgpu with uv from ${REPO_URL}@${REF}"
  uv tool install --force "$SPEC"
  if [ "$WITH_COLAB" = 1 ]; then
    say "Installing Google Colab CLI (google-colab-cli)"
    uv tool install --force --python ">=3.12" google-colab-cli || say "Colab CLI install failed; run: uv tool install google-colab-cli"
  fi
elif command -v pipx >/dev/null 2>&1; then
  PY="$(find_python 10)" || die "Python >= 3.10 not found."
  say "Installing zgpu with pipx from ${REPO_URL}@${REF}"
  pipx install --force --python "$PY" "$SPEC"
  if [ "$WITH_COLAB" = 1 ]; then
    if PY12="$(find_python 12)"; then
      pipx install --force --python "$PY12" google-colab-cli
    else
      say "Google Colab CLI needs Python >= 3.12; install it later: pipx install google-colab-cli"
    fi
  fi
else
  PY="$(find_python 10)" || die "Python >= 3.10 not found."
  if [ "$WITH_COLAB" = 1 ] && PY12="$(find_python 12)"; then PY="$PY12"; fi
  PREFIX="${ZGPU_PREFIX:-$HOME/.local/share/zgpu}"
  BIN="$HOME/.local/bin"
  say "Installing zgpu into $PREFIX/venv (no uv/pipx found)"
  "$PY" -m venv "$PREFIX/venv"
  "$PREFIX/venv/bin/python" -m pip install -q --upgrade pip
  "$PREFIX/venv/bin/python" -m pip install -q --upgrade "$SPEC"
  mkdir -p "$BIN"
  ln -sf "$PREFIX/venv/bin/zgpu" "$BIN/zgpu"
  if [ "$WITH_COLAB" = 1 ]; then
    if py_ok "$PREFIX/venv/bin/python" 12; then
      "$PREFIX/venv/bin/python" -m pip install -q --upgrade google-colab-cli
      ln -sf "$PREFIX/venv/bin/colab" "$BIN/colab"
    else
      say "Google Colab CLI needs Python >= 3.12; install it later: pip install google-colab-cli"
    fi
  fi
  case ":$PATH:" in *":$BIN:"*) ;; *) say "Add $BIN to your PATH, e.g.: echo 'export PATH=\"$BIN:\$PATH\"' >> ~/.bashrc" ;; esac
fi

say "Done. Next:"
cat <<'NEXT'
  mkdir my-experiment && cd my-experiment
  zgpu init          # config/experiment.yaml, AGENTS.md, logs/
  zgpu auth          # one time: Colab login + Drive access
  zgpu run --prompt "..." --drive "MyDrive/datasets/..."
NEXT
