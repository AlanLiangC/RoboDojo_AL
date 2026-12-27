#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$ROOT"
shared="${TWIN_RUNTIME:-$ROOT/../NomosWAM/.runtime}"
shared="$(realpath "$shared")"
vendor="$shared/sim/RoboTwin"
site="$shared/envs/rt311/lib/python3.11/site-packages"
test -d "$vendor/assets" && test -d "$site/sapien" || { echo "Set TWIN_RUNTIME to a prepared RoboTwin runtime"; exit 1; }
if [[ ! -x "$R/twin/bin/python" ]]; then uv venv --python 3.11 "$R/twin"; fi
uv pip install --python "$R/twin/bin/python" pyarrow==19.0.1 imageio-ffmpeg "ipython<9" websockets==15.0.1 "pydantic>=2.5" msgpack
uv pip install --python "$R/twin/bin/python" --no-deps msgpack-numpy==0.4.8
printf "import site; site.addsitedir('%s')\n" "$site" >"$R/twin/lib/python3.11/site-packages/shared.pth"
mkdir -p "$R/RoboTwin"
for d in assets envs description task_config; do ln -sfn "$vendor/$d" "$R/RoboTwin/$d"; done
ln -sfn "$("$R/twin/bin/python" -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" "$R/bin/ffmpeg"
