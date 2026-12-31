#!/usr/bin/env bash
# Removes what deploy/linux/install.sh added. Guide: docs/R740_SETUP.md
#
#   sudo deploy/linux/uninstall.sh                # remove the program and service; keep your model and settings
#   sudo deploy/linux/uninstall.sh --remove-data  # also delete the model copy, settings and the 'stratagem' user
#
# It never touches the Project-Stratagem folder you downloaded, or anything
# on your PC.
set -euo pipefail

REMOVE_DATA=0
for arg in "$@"; do
  case "$arg" in
    --remove-data) REMOVE_DATA=1 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "Unknown option: $arg (try --help)" >&2; exit 2 ;;
  esac
done

say() { printf '\n==> %s\n' "$*"; }
[ "$(id -u)" -eq 0 ] || { echo "Run it with sudo:  sudo $0 $*" >&2; exit 1; }

if [ -f /etc/systemd/system/stratagem.service ]; then
  say "Stopping and removing the service"
  systemctl disable --now stratagem.service 2>/dev/null || true
  rm -f /etc/systemd/system/stratagem.service
  systemctl daemon-reload
  systemctl reset-failed stratagem.service 2>/dev/null || true
else
  say "The service isn't installed"
fi

if [ -f /opt/stratagem/.installed-by-stratagem ]; then
  say "Removing the program (/opt/stratagem)"
  rm -rf /opt/stratagem
elif [ -e /opt/stratagem ]; then
  echo "Left /opt/stratagem alone: install.sh didn't make it." >&2
fi

if [ "$REMOVE_DATA" -eq 1 ]; then
  say "Deleting the model copy and settings (/var/lib/stratagem, /etc/stratagem)"
  rm -rf /var/lib/stratagem /etc/stratagem
  if getent passwd stratagem >/dev/null; then userdel stratagem; fi
  if getent group stratagem >/dev/null; then groupdel stratagem 2>/dev/null || true; fi
  say "Done. Everything install.sh made is gone."
else
  say "Done. Kept your model copy (/var/lib/stratagem) and settings (/etc/stratagem)."
  echo "Run it again with --remove-data to delete those too."
fi
