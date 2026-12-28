# Install zgpu straight from GitHub on Windows, no clone needed:
#
#   irm https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.ps1 | iex
#
# Env: ZGPU_REF (branch/tag, default main), ZGPU_REPO
# Note: Google's Colab CLI runs on Linux/macOS only. On Windows, use WSL and install.sh
# for the full flow; this script installs zgpu itself (init, check, profile, status, data tools).
$ErrorActionPreference = "Stop"
$Repo = if ($env:ZGPU_REPO) { $env:ZGPU_REPO } else { "https://github.com/joshungpv/Zero-gpu-trainer" }
$Ref = if ($env:ZGPU_REF) { $env:ZGPU_REF } else { "main" }
$Spec = "zero-gpu-trainer[keyring] @ git+$Repo@$Ref"

function Say($msg) { Write-Host "[zgpu] $msg" -ForegroundColor Cyan }

if (Get-Command uv -ErrorAction SilentlyContinue) {
    Say "Installing zgpu with uv from $Repo@$Ref"
    uv tool install --force $Spec
} elseif (Get-Command pipx -ErrorAction SilentlyContinue) {
    Say "Installing zgpu with pipx from $Repo@$Ref"
    pipx install --force $Spec
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    Say "Installing zgpu with pip (user) from $Repo@$Ref"
    py -3 -m pip install --user --upgrade $Spec
} else {
    throw "Python 3.10+ not found. Install it from python.org (or install uv), then run this again."
}

Write-Warning "Google Colab CLI is Linux/macOS only. For 'zgpu auth' and 'zgpu run' on Windows, use WSL:"
Write-Host  "  wsl -- bash -c 'curl -fsSL https://raw.githubusercontent.com/joshungpv/Zero-gpu-trainer/main/install.sh | bash'"
Say "Done. Next: mkdir my-experiment; cd my-experiment; zgpu init"
