#!/bin/sh
set -eu
cd "$(dirname "$0")"
sha256sum -c models/SHA256SUMS
backend=${1:-cu132}
case "$backend" in
    cu132|cpu) ;;
    *) echo "Usage: ./setup.sh [cu132|cpu]" >&2; exit 2 ;;
esac

# Qt's X11 plugin needs this system library even when PySide6 comes from pip.
if [ -f /etc/debian_version ] && command -v apt-get >/dev/null &&
    [ "$(dpkg-query -W -f='${db:Status-Status}' libxcb-cursor0 2>/dev/null || true)" != installed ]; then
    echo "Installing libxcb-cursor0 for Qt on X11..."
    if [ "$(id -u)" -eq 0 ]; then
        apt-get install -y libxcb-cursor0
    elif command -v sudo >/dev/null; then
        sudo apt-get install -y libxcb-cursor0
    else
        echo "Ask an administrator to install libxcb-cursor0, then rerun setup." >&2
        exit 1
    fi
fi

python3 -m venv .venv
.venv/bin/python -m pip install "torch==2.15.0+$backend" "torchvision==0.29.2+$backend" --index-url "https://download.pytorch.org/whl/$backend"
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
