#!/bin/bash
# Installs cropink and the two outside packages it reads from, into the Python environment that is active now.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python}
$PY -m pip --version > /dev/null || { echo "pip is missing in this Python environment"; exit 1; }
mkdir -p outside
[ -d outside/windsync ] || git clone -q https://github.com/mevlanayalcin/vesuvius-windsync outside/windsync
git -C outside/windsync checkout -q ab979e4
[ -d outside/villa ] || git clone -q --filter=blob:none --no-checkout https://github.com/ScrollPrize/villa outside/villa
git -C outside/villa sparse-checkout set vesuvius/src
git -C outside/villa checkout -q 71b92c0c0fd64c5b4bd573a59c651540c63af160
$PY -m pip install -q -r requirements.txt
$PY -m pip install -q -e .
# makes the two outside packages importable here, without their own much larger dependency lists
printf '%s\n%s\n' "$PWD/outside/windsync" "$PWD/outside/villa/vesuvius/src" > "$($PY -c 'import site; print(site.getsitepackages()[0])')/cropink-outside.pth"
$PY -c 'import cropink.strip, vesuvius_windsync.wsm_bridge, vesuvius.ink_detection.models.model, torch; print("cropink is ready; graphics card found:", torch.cuda.is_available())'
