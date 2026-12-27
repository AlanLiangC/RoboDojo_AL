#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$ROOT"
[[ -x "$R/vla/bin/python" ]] || uv venv "$R/vla" --python 3.11
site="$R/vla/lib/python3.11/site-packages"
printf '%s\n' "$R/dojo/lib/python3.11/site-packages" "$R/twin/lib/python3.11/site-packages" > "$site/inference.pth"
uv pip install --python "$R/vla/bin/python" --no-deps lerobot==0.4.4 accelerate==1.12.0 datasets==4.1.1 \
  'av==15.1.0' draccus==0.10.0 deepdiff==8.6.1 orderly-set multiprocess==0.70.16 dill==0.3.8 pandas==2.2.3 pytz \
  'websockets==15.0.1' huggingface_hub==0.36.2 hydra-core==1.3.2 timm==1.0.22 sentencepiece==0.2.1 \
  pyserial jsonlines termcolor diffusers==0.35.2 torchdiffeq safetensors==0.6.2 'setuptools<81'
uv pip install --python "$R/vla/bin/python" --no-deps typing-inspect mypy-extensions mergedeep pyyaml-include==1.4.1 more-itertools xxhash num2words docopt
uv pip install --python "$R/vla/bin/python" --no-deps antlr4-python3-runtime==4.9.3 omegaconf==2.3.0 ftfy regex GitPython gitdb smmap
[[ -x "$R/xvla/bin/python" ]] || uv venv "$R/xvla" --python 3.11
printf "import site; site.addsitedir('%s')\n" "$site" >"$R/xvla/lib/python3.11/site-packages/inference.pth"
uv pip install --python "$R/xvla/bin/python" --no-deps transformers==4.51.3 tokenizers==0.21.4
wan="${WAN_ROOT:-$ROOT/../../pure_checkpoints/Wan-AI/Wan2.2-TI2V-5B}"
if [[ -d "$wan" ]]; then
  mkdir -p checkpoints/shared/Wan-AI
  for name in Wan2.2-TI2V-5B Wan2.1-T2V-1.3B; do
    link="checkpoints/shared/Wan-AI/$name"
    [[ -e "$link" || -L "$link" ]] || ln -s "$(realpath "$wan")" "$link"
  done
fi
