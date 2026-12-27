#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
cd "$ROOT"
[[ -x "$R/dojo/bin/python" ]] || uv venv "$R/dojo" --python 3.11 --seed
install_packages() { uv pip install --python "$R/dojo/bin/python" "$@"; }
shared="$(realpath "${TWIN_RUNTIME:-$ROOT/../NomosWAM/.runtime}")/envs/rt311/lib/python3.11/site-packages"
site="$R/dojo/lib/python3.11/site-packages"
# Both PyTorch wheels use the same CUDA 12.6 libraries. Reuse files, keep package metadata private.
if [[ -d "$shared/nvidia" && ! -e "$site/nvidia" ]]; then
    cp -as "$shared/nvidia" "$shared/cusparselt" "$site/"
    cp -r "$shared"/nvidia_*_cu12-*.dist-info "$site/"
fi
install_packages 'isaacsim[all]==5.1.0' isaacsim-extscache-physics==5.1.0 --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
install_packages toml 'setuptools<81' 'wheel==0.45.1' 'packaging==23.0' 'setuptools_scm<9'
install_packages --no-build-isolation --no-deps -e third_party/IsaacLab/source/isaaclab -e third_party/IsaacLab/source/isaaclab_assets -e third_party/IsaacLab/source/isaaclab_tasks -e third_party/curobo
install_packages numpy==1.26.0 packaging==23.0 typing_extensions==4.12.2 filelock==3.13.1 websockets==12.0 scipy==1.15.3 warp-lang==1.11.0 click==8.1.7 psutil==5.9.8 wheel==0.45.1 starlette==0.45.3 'onnx>=1.18,<1.22' 'ipython<9' \
    transforms3d h5py omegaconf shapely msgpack-numpy prettytable==3.3.0 hidapi==0.14.0.post2 gymnasium==1.2.1 'pyglet<2' einops flatdict==4.0.0 'protobuf>=4.25.8,!=5.26.0' tensorboard \
    importlib_resources numpy-quaternion tqdm viser yourdfpy 'cuda-core[cu12]>=0.7' 'transformers==4.57.6' 'pytest<9' pytest-mock junitparser flaky pin-pink==3.1.0 daqp==0.7.2 dex-retargeting==0.4.6
if [[ -n "${KIT_WHEELS:-}" ]]; then
    install_packages --no-deps "$KIT_WHEELS"/isaacsim_extscache_kit-*.whl "$KIT_WHEELS"/isaacsim_extscache_kit_sdk-*.whl
else
    install_packages --no-deps isaacsim-extscache-kit==5.1.0 isaacsim-extscache-kit-sdk==5.1.0 --index-url https://pypi.nvidia.com
fi
bash web/build_compat.sh
