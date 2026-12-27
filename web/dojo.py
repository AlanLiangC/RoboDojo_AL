"""Supervise XPolicyLab and the native RoboDojo client within one job process group."""

import os
import subprocess
import time

from web import sgr_general
from web.common import COIN_POLICIES, ROOT, RUNTIME, SGR_POLICIES, command, progress, read
from web.weights import ADAPTERS


def renderer_gpu(gpu):
    """Kit addresses Vulkan adapters globally, even when CUDA exposes one device."""
    value = str(os.getenv("VULKAN_GPU", gpu))
    return int(value) if value.isdecimal() else 0


def main():
    folder, cfg = command()
    if cfg["policy"] not in ("zero", *COIN_POLICIES, *SGR_POLICIES, *sgr_general.MODES):
        from web.download import prepare

        prepare(folder, cfg)
    builtin = {key: (name, "twin") for key, name in COIN_POLICIES.items()}
    builtin.update(dict.fromkeys((*SGR_POLICIES, *sgr_general.MODES), ("SGR_WAM", "vla")))
    policy, runtime = (builtin | ADAPTERS)[cfg["policy"]]
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", DIFFSYNTH_SKIP_DOWNLOAD="true")
    progress(folder, "加载 VPP2 · Video + Action2B" if policy == "VPP2" else "加载策略")
    server = subprocess.Popen([RUNTIME / runtime / "bin/python", "-u", "-m", "web.policy"])
    try:
        for _ in range(900):
            if server.poll() is not None:
                raise RuntimeError("XPolicyLab exited before becoming ready")
            port = read(folder / "port.json")
            if port:
                break
            time.sleep(1)
        else:
            raise TimeoutError("Policy startup timed out")
        progress(folder, "启动 Isaac Sim")
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:16])
        os.environ.update(
            XDG_DATA_HOME=str(RUNTIME / "kit107"),
            ROBODOJO_RUN_ID=folder.name,
            EVAL_WEB_ACTION="ee" if policy in ("X_VLA", "VPP2") else "joint",
            EVAL_NUM=str(cfg["episodes"]),
            OMNI_KIT_ACCEPT_EULA="YES",
            ACCEPT_EULA="Y",
            PRIVACY_CONSENT="N",
        )
        subprocess.run(
            [
                RUNTIME / "dojo/bin/python",
                "-u",
                ROOT / "src/eval_client/main.py",
                "--task_name",
                cfg["task"],
                "--env_cfg_type",
                "arx_x5",
                "--num_envs",
                "1",
                "--enable_cameras",
                "--headless",
                "--device_id",
                "0",
                "--kit_args",
                " --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera"
                " --/plugins/carb.tasking.plugin/threadCount=16 --/plugins/omni.tbb.globalcontrol/maxThreadCount=16"
                " --/crashreporter/enabled=false --/renderer/multiGpu/enabled=false"
                f" --/renderer/activeGpu={renderer_gpu(cfg.get('gpu', 0))}",
                "--policy_name",
                policy,
                "--port",
                str(port),
                "--host",
                "127.0.0.1",
                "--additional_info",
                "web",
                "--seed",
                str(cfg["seed"]),
            ],
            check=True,
        )
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()


if __name__ == "__main__":
    main()
