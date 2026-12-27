#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$ROOT"
git submodule update --init XPolicyLab third_party/IsaacLab third_party/curobo
mkdir -p data checkpoints/torch/hub/checkpoints
link_dataset() {
    [[ -e "$1" ]] || { echo "Missing directory $1" >&2; exit 1; }
    if [[ ! -e "$2" && ! -L "$2" ]]; then ln -s "$1" "$2"; fi
    [[ "$1" -ef "$2" ]] || { echo "Existing $2 points elsewhere" >&2; exit 1; }
}
dojo="${DOJO_DATA:-/inspire/dataset/robodojo/v1}"
source web/assets.sh
link_dataset "$dojo/ckpt/RoboDojo" checkpoints/RoboDojo
link_dataset "$dojo/data/RoboDojo" data/RoboDojo
link_dataset "${TWIN_DATA:-/inspire/dataset/fastwam-robotwin-libero/version-20260810/robotwin2.0/robotwin2.0}" data/RoboTwin
[[ -x "$R/web/bin/python" ]] || uv venv "$R/web" --python 3.11
uv pip install --python "$R/web/bin/python" fastapi==0.116.1 uvicorn==0.35.0 httpx==0.28.1 pyyaml==6.0.3
bash web/setup_twin.sh
"$R/twin/bin/python" -c 'from torchvision.models import ResNet18_Weights; ResNet18_Weights.DEFAULT.get_state_dict(check_hash=True)'
bash web/setup_dojo.sh
bash web/setup_dojonet.sh
bash web/setup_vla.sh
