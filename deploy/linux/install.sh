#!/usr/bin/env bash
# Installs Stratagem's chat server on a Linux server as a background service.
# Works on most Linux systems that use systemd (Ubuntu, Debian, Fedora, Rocky,
# AlmaLinux, openSUSE, Arch...). Guide: docs/R740_SETUP.md
#
#   sudo deploy/linux/install.sh           # install or update; doesn't start it
#   sudo deploy/linux/install.sh --start   # also switch it on now and at every boot
#
# What it makes (and deploy/linux/uninstall.sh removes):
#   /opt/stratagem/                 the program and its own Python (a "venv")
#   /etc/stratagem/stratagem.env    settings (kept if it already exists)
#   /var/lib/stratagem/checkpoints/ where you copy the model
#   /etc/systemd/system/stratagem.service
#   a system user called "stratagem" that the service runs as (no password, no login)
#
# It downloads PyTorch (the CPU version) and nothing else. No telemetry.
set -euo pipefail

START=0
for arg in "$@"; do
  case "$arg" in
    --start) START=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
fail() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" -eq 0 ] || fail "run it with sudo:  sudo $0 $*"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[ -f "$REPO/model/pyproject.toml" ] || fail "can't find model/pyproject.toml. Run this from inside the Project-Stratagem folder."
if [ ! -d /run/systemd/system ] || ! command -v systemctl >/dev/null; then
  fail "this computer doesn't use systemd, so the service can't be installed this way."
fi

# ----- Python 3.10 or newer, with venv -----
PYTHON="${PYTHON:-python3}"
python_help() {
  echo "Install Python 3 with venv first, then run this again:" >&2
  echo "  Ubuntu / Debian:        sudo apt install python3 python3-venv" >&2
  echo "  Fedora / Rocky / Alma:  sudo dnf install python3" >&2
  echo "  openSUSE:               sudo zypper install python3" >&2
  echo "  Arch:                   sudo pacman -S python" >&2
}
if ! command -v "$PYTHON" >/dev/null; then python_help; fail "python3 isn't installed."; fi
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  fail "Stratagem needs Python 3.10 or newer; this one is $("$PYTHON" --version 2>&1)."
fi
if ! "$PYTHON" -c 'import venv, ensurepip' 2>/dev/null; then python_help; fail "Python's venv part is missing."; fi

# ----- The service's own user -----
say "Making the 'stratagem' user (if it isn't there yet)"
getent group stratagem >/dev/null || groupadd --system stratagem
if ! getent passwd stratagem >/dev/null; then
  NOLOGIN="$(command -v nologin || echo /bin/false)"
  useradd --system --gid stratagem --home-dir /var/lib/stratagem --no-create-home \
    --shell "$NOLOGIN" --comment "Stratagem chat server" stratagem
fi

# ----- Folders -----
say "Making folders"
install -d -m 0755 -o root -g root /opt/stratagem
install -d -m 0750 -o stratagem -g stratagem /var/lib/stratagem /var/lib/stratagem/checkpoints
install -d -m 0750 -o root -g stratagem /etc/stratagem
touch /opt/stratagem/.installed-by-stratagem

# ----- The program -----
say "Copying Stratagem's model code to /opt/stratagem/model"
rm -rf /opt/stratagem/model.new
cp -a "$REPO/model" /opt/stratagem/model.new
rm -rf /opt/stratagem/model.new/tests /opt/stratagem/model.new/build /opt/stratagem/model.new/*.egg-info
rm -rf /opt/stratagem/model
mv /opt/stratagem/model.new /opt/stratagem/model
chown -R root:root /opt/stratagem/model

say "Setting up its own Python in /opt/stratagem/venv (this downloads PyTorch, about 200 MB)"
[ -x /opt/stratagem/venv/bin/python ] || "$PYTHON" -m venv /opt/stratagem/venv
/opt/stratagem/venv/bin/python -m pip install --quiet --upgrade pip
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
/opt/stratagem/venv/bin/python -m pip install --quiet torch --index-url "$TORCH_INDEX"
/opt/stratagem/venv/bin/python -m pip install --quiet --upgrade /opt/stratagem/model
/opt/stratagem/venv/bin/python -c 'import torch, stratagem_model; print("PyTorch", torch.__version__, "ready")'

# ----- Settings and service -----
if [ -f /etc/stratagem/stratagem.env ]; then
  say "Keeping your settings in /etc/stratagem/stratagem.env"
else
  say "Writing settings to /etc/stratagem/stratagem.env"
  install -m 0640 -o root -g stratagem "$REPO/deploy/linux/stratagem.env" /etc/stratagem/stratagem.env
fi
say "Installing the service (stratagem.service)"
install -m 0644 -o root -g root "$REPO/deploy/linux/stratagem.service" /etc/systemd/system/stratagem.service
systemctl daemon-reload

CHECKPOINT="$(sed -n 's/^STRATAGEM_CHECKPOINT=//p' /etc/stratagem/stratagem.env | tail -n 1)"
if [ -n "$CHECKPOINT" ] && [ -f "$CHECKPOINT/model.pt" ]; then
  HAVE_MODEL=1
else
  HAVE_MODEL=0
fi

if [ "$START" -eq 1 ]; then
  [ "$HAVE_MODEL" -eq 1 ] || fail "no model in ${CHECKPOINT:-the folder in stratagem.env} yet. Copy it there first (docs/R740_SETUP.md, step 5)."
  say "Switching it on (now and at every boot)"
  systemctl enable stratagem.service
  systemctl restart stratagem.service
  echo "Watch it start with:  journalctl -u stratagem -f"
elif systemctl is-active --quiet stratagem.service; then
  say "Updated. Restarting the running service so it uses the new version"
  systemctl restart stratagem.service
else
  say "Installed. It isn't running yet."
  if [ "$HAVE_MODEL" -eq 0 ]; then
    echo "Next: copy the model into ${CHECKPOINT:-/var/lib/stratagem/checkpoints/stratagem-chat} (docs/R740_SETUP.md, step 5),"
    echo "then run:  sudo systemctl enable --now stratagem"
  else
    echo "Switch it on with:  sudo systemctl enable --now stratagem"
  fi
fi
