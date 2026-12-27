#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$ROOT"
export ADAPT_MODEL="${1:-Adaptive}" ADAPT_FIRST="${3:-32}"
export XDG_DATA_HOME="$R/kit107" ROBODOJO_RUN_ID="adaptive_$(date +%s)_$$" EVAL_NUM=4
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=N CUDA_VISIBLE_DEVICES=0
cpus=$(python -c 'import os;print(",".join(map(str,sorted(os.sched_getaffinity(0))[:16])))')
echo "eval_result/Adaptive/reruns/$ROBODOJO_RUN_ID"
exec taskset -c "$cpus" "$R/dojo/bin/python" -u -m web.adaptive.rollout \
    --task_name deposit_coin --env_cfg_type arx_x5 --num_envs 4 --enable_cameras --headless --device_id 0 \
    --kit_args " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16 --/crashreporter/enabled=false --/renderer/multiGpu/enabled=false --/renderer/activeGpu=0" \
    --policy_name demo_policy --port 12345 --additional_info adaptive --seed "${2:-2}"
