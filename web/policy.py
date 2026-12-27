"""Launch an XPolicyLab policy with a run-local checkpoint alias."""

import asyncio
import importlib
import os
from urllib.parse import urlparse

import yaml

from web import sgr_general
from web.common import COIN_POLICIES, ROOT, SGR_CHECKPOINT, SGR_FASTWAM, SGR_POLICIES, command, save
from web.weights import BASE, family, processor, root_for, selected


def policy_name(cfg):
    return "SGR_WAM" if cfg["policy"] in (*SGR_POLICIES, *sgr_general.MODES) else family(cfg["policy"])


def model_config(folder, cfg, port):
    from XPolicyLab.utils.process_data import get_action_dim

    name = policy_name(cfg)
    model = yaml.safe_load((ROOT / f"XPolicyLab/policy/{name}/deploy.yml").read_text())
    action = "ee" if name in ("X_VLA", "VPP2") else "joint"
    task = cfg["task"].removesuffix("_random")
    seed = cfg["seed"]
    root = root_for(name, cfg) if name not in ("SGR_WAM", "demo_policy") else None
    model.update(
        port=port,
        host="127.0.0.1",
        bench_name="RoboDojo",
        task_name=cfg["task"],
        env_cfg_type="arx_x5",
        action_type=action,
        seed=cfg["seed"],
        action_dim=get_action_dim("arx_x5", action),
    )
    if cfg["policy"] in sgr_general.MODES:
        sgr_general.configure(model, folder, cfg)
    elif name == "SGR_WAM":
        import hashlib

        decision, intervention = SGR_POLICIES[cfg["policy"]]
        model.update(checkpoint_path=str(SGR_CHECKPOINT), decision=decision, intervention=intervention)
        world = SGR_CHECKPOINT / "world.safetensors"
        actor = SGR_CHECKPOINT / "actor.safetensors"
        motor = ROOT / "checkpoints/Adaptive/model.safetensors"
        files = (world, actor, motor)
        extra = {}
        if cfg["policy"] in SGR_FASTWAM:
            # Layout seed varies independently of this fixed reference checkpoint.
            ref = model_config(folder, dict(cfg, policy="fastwam", seed=0), port)
            model["fastwam"] = ref
            from pathlib import Path

            files += (Path(ref["checkpoint_path"]), Path(ref["dataset_stats_path"]))
            extra = dict(base="FastWAM step_020000", baseSeed=0, basePath=ref["checkpoint_path"])
        save(
            folder / "weights.json",
            dict(
                name=name,
                revision=hashlib.sha256(world.read_bytes()).hexdigest(),
                actor=hashlib.sha256(actor.read_bytes()).hexdigest(),
                motor=hashlib.sha256(motor.read_bytes()).hexdigest(),
                source="project",
                files=len(files),
                bytes=sum(path.stat().st_size for path in files),
                downloadBytes=0,
                path=str(SGR_CHECKPOINT),
                decision=decision,
                intervention=intervention,
                **extra,
            ),
        )
    elif name == "ACT":
        os.environ["ACT_ACTION_DIM"] = str(model["action_dim"])
        directory = root / f"act-RoboDojo-{task}/arx_x5-100-joint"
        alias = folder / "checkpoint"
        alias.mkdir(exist_ok=True)
        for src, dst in [
            (f"policy_epoch_6000_seed_{cfg['seed']}.ckpt", "policy_last.ckpt"),
            ("dataset_stats.pkl", "dataset_stats.pkl"),
        ]:
            path = alias / dst
            if not path.exists():
                path.symlink_to(directory / src)
        model.update(ckpt_dir=str(alias), temporal_agg=cfg["policy"] == "act")
        print("ACT", directory, "seed", cfg["seed"], "temporal_agg", model["temporal_agg"])
    elif name == "SmolVLA":
        # Official exports use both 010000 and 100000 depending on task and seed.
        weights = next(rel for rel, _, _ in selected(name, task, seed) if rel.endswith("/model.safetensors"))
        path = (root / weights).parent
        model.update(pretrained_path=str(path), smovla_vlm_path=str(processor(name)[0]))
    elif name == "X_VLA":
        path = root / f"RoboDojo-sim-arx_x5-ee-{seed}" / "ckpt-100000"
        model.update(model_path=str(path), processor_path=str(processor(name)[0]))
    elif name == "VPP2":
        from web.vpp2_assets import BUNDLE, WAN, validate

        options = validate()["inference"]
        bundle = root / BUNDLE
        model.update(
            ckpt_name=BUNDLE,
            checkpoint_path=str(bundle / "action.pt"),
            video_checkpoint_path=str(bundle / "video.pt"),
            dataset_stats_path=str(bundle / "dataset_stats.json"),
            wan_model_dir=str(root / WAN),
            num_inference_steps=options["steps"],
            sigma_shift=options["shift"],
            action_horizon=options["horizon"],
            replan_steps=options["replan"],
            history_stride=options["history_stride"],
        )
    elif name == "FastWAM":
        from hydra.core.config_store import ConfigStore

        # Use native Wan T5 / VAE files already mounted in this workspace.
        ConfigStore.instance().store(
            name="dojo_local", node={"defaults": ["sim_robotwin", "_self_"], "model": {"redirect_common_files": False}}
        )
        model["sim_cfg_name"] = "dojo_local"
        path = root / f"RoboDojo-sim-arx_x5-joint-{seed}"
        os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(BASE)
        model.update(
            checkpoint_path=str(path / "checkpoints/weights/step_020000.pt"),
            dataset_stats_path=str(path / "dataset_stats.json"),
            allow_dummy_policy=False,
        )
    print(f"XPolicyLab {name} / {action} / {root} / seed {seed}")
    return model


async def serve():
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    folder, cfg = command()
    if cfg["policy"] in COIN_POLICIES and cfg["policy"] != "coinik":
        import sys

        sys.path.append(str(ROOT / ".runtime/netdeps"))
        from web.dojonet.runtime import Model

        model = Model(ROOT / "checkpoints" / COIN_POLICIES[cfg["policy"]])
        manifest = cfg["policy"] if cfg["policy"] in ("coupled", "adaptive") else "dojonet"
        save(folder / f"{manifest}.json", model.config)
    elif cfg["policy"] == "coinik":
        from web.coin.model import Model

        model = Model()
        save(folder / "coin-weights.json", {key: value.tolist() for key, value in model.w.items()})
    else:
        model_cls = importlib.import_module(f"XPolicyLab.policy.{policy_name(cfg)}.model").Model
        settings = model_config(folder, cfg, 0)
        if cfg["policy"] == "vpp2":
            from web.vpp2_runtime import load

            model = load(model_cls, settings)
        elif cfg["policy"] in SGR_FASTWAM:
            from web.sgr_transfer import Transfer

            model = Transfer(settings)
        else:
            model = model_cls(settings)
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    save(folder / "port.json", urlparse(server.url).port)
    await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(serve())
