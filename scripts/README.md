# RoboDojo scripts

## Public entry points

| Script | Purpose |
| --- | --- |
| [robodojo.sh](robodojo.sh) | Main CLI: `doctor`, `eval`, `client`, `smoke`, `benchmark`, `dimensions`, `summarize`, `tasks` |
| [vlm_rubric.sh](vlm_rubric.sh) | VLM grading: `list`, `eval`, `judge`, `status`, `apply`, `restore` |
| [install.sh](install.sh) | One-time environment setup (conda, Isaac Sim, submodules) |
| [init_assets.sh](init_assets.sh) | Download robot/object assets |
| [download_vpp2.sh](download_vpp2.sh) | Download the VPP2 `joint2b_s100000` evaluation bundle and Wan encoders directly from ModelScope |
| [eval_policy.sh](eval_policy.sh) | Isaac Sim eval client (called by `robodojo.sh client` and XPolicyLab) |

Use `bash scripts/vlm_rubric.sh list` to list tasks with VLM grading rules.
For batch grading, use `bash scripts/vlm_rubric.sh eval`. For a single saved run, use `bash scripts/vlm_rubric.sh judge --run-dir <dir>`.

## VPP2 evaluation weights

Run from the project root on Linux with Bash, curl, GNU coreutils and flock.

```bash
bash scripts/download_vpp2.sh --probe
bash scripts/download_vpp2.sh --dry-run
bash scripts/download_vpp2.sh
bash scripts/download_vpp2.sh --verify
```

The script bypasses proxy settings and curl startup files, including on redirects.
It reads [vpp2_eval.tsv](vpp2_eval.tsv) alongside the script to check sizes
and SHA-256 hashes for 14 files (53.51 GB total). It links
matching encoder files from `checkpoints/shared/Wan-AI/Wan2.2-TI2V-5B`.
Set `VPP2_REUSE_DIR` to use another local Wan directory. Keep the source directory
available while using the links.

Rerun the same download command to resume interrupted `.part` files. The script
stores files in `checkpoints/VPP2/official/` and links the verified release into
`XPolicyLab/policy/VPP2/` without replacing existing adapter files. See the
[adapter instructions](../XPolicyLab/policy/VPP2/README.md) for the separate
code and Python environment setup. For the local evaluator, follow the
[Web integration instructions](../web/README.md#vpp2-官方权重).

## Typical eval flow

```text
robodojo.sh eval
  -> scripts/internal/run_policy_eval.sh
    -> policy server (localhost) + sim client

Split / multi-machine:

robodojo.sh server  ->  scripts/internal/run_policy_server.sh  ->  policy server (bind 0.0.0.0)
robodojo.sh client  ->  scripts/eval_policy.sh  ->  src/eval_client/main.py
```

Run one or more official capability dimensions in a benchmark sweep:

```bash
bash scripts/robodojo.sh dimensions
bash scripts/robodojo.sh benchmark \
  --dimension memory,long-horizon \
  --policy-dir XPolicyLab/policy/<POLICY> \
  --ckpt <CHECKPOINT> \
  --policy-env <ENV> \
  --eval-num native
```

Available dimensions are `generalization`, `memory`, `precision`,
`long-horizon`, and `open`. Generalization includes both the 12 standard tasks
and their 12 runnable `_random` layout variants. Combine `--dimension` with
`--only` or `--tasks-file` to narrow a dimension further.

## Auto multi-GPU grouping

`robodojo.sh smoke` and `robodojo.sh benchmark` now support balanced
multi-GPU execution driven by the runtime table in `../optimal_8group.txt`.
Pass a concrete GPU id list and RoboDojo will partition the selected tasks
online instead of relying on a hard-coded task group.

Dry-run example:

```bash
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt YOUR_CHECKPOINT_NAME \
  --policy-env RoboDojo \
  --eval-num 1 \
  --gpu-ids 0,2,5,7 \
  --dry-run
```

Launch only a subset of tasks:

```bash
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/ACT \
  --ckpt YOUR_CHECKPOINT_NAME \
  --policy-env RoboDojo \
  --eval-num native \
  --only imitate_sorting_sequence,pour_by_language,play_tic_tac_toe \
  --gpu-ids 0,1,3
```

## Internal (`internal/`)

Not intended for direct daily use. Called by `robodojo.sh` or policy utilities.

| File | Called by |
| --- | --- |
| [verify_install.sh](internal/verify_install.sh) | `robodojo.sh doctor` |
| [task_inventory.py](internal/task_inventory.py) | `robodojo.sh tasks` |
| [smoke_all_tasks.sh](internal/smoke_all_tasks.sh) | `robodojo.sh smoke` / `benchmark` |
| [summarize_result.py](internal/summarize_result.py) | `robodojo.sh summarize` |
| [stat_score_distribution.py](internal/stat_score_distribution.py) | Offline score histogram analysis (manual) |

## Docker

Container install and smoke tests live under [../docker/](../docker/), not here.

## Policy-specific scripts

Training, data prep, and per-policy `eval.sh` live in [../XPolicyLab/policy/](../XPolicyLab/policy/) (submodule).
