"""Single-GPU inference for the upstream joint Video + Action2B evaluation release."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import copy
import os
import time
from unittest.mock import patch

import torch
from torch import nn


def prefetch(blocks):
    """Fault in mmap-backed weights before the client's first timed request."""
    page_size = os.sysconf("SC_PAGE_SIZE")

    def touch(block):
        for tensor in block.parameters():
            if tensor.is_contiguous() and tensor.numel():
                raw = tensor.detach().reshape(-1).view(torch.uint8).numpy()
                raw[::page_size].sum()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(touch, blocks))


class StreamedBlocks(nn.ModuleList):
    """MoT indexes individual blocks and uses their sublayers directly.

    Keep the original tensors on CPU. Materialize only the requested block
    on the inference device, preserving tied tensors and checkpoint dtypes.
    """

    def __init__(self, blocks, device):
        super().__init__(blocks)
        self.device = device
        self.eval()

    def __getitem__(self, index):
        block = super().__getitem__(index)
        tensors = (*block.parameters(), *block.buffers())
        return copy.deepcopy(block, {id(p): p.detach().to(self.device) for p in tensors})

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]


def place_model(model, device):
    model.requires_grad_(False)
    # Both the video expert and the MoT refer to the same module.
    video, text = model.video_expert, model.text_encoder
    video_blocks, text_blocks = video.blocks, text.blocks
    prefetch([*video_blocks, *text_blocks])
    video.blocks, text.blocks = nn.ModuleList(), nn.ModuleList()
    model.device = device
    model.to(device)
    video.blocks = StreamedBlocks(video_blocks, device)
    text.blocks = StreamedBlocks(text_blocks, device)
    model.eval()


def load(model_cls, cfg):
    if not torch.cuda.is_available():
        raise RuntimeError("VPP2 requires a CUDA GPU")
    os.environ["VPP2_TORCH_LOAD_MMAP"] = "1"
    os.environ["VPP2_LOAD_ASSIGN"] = "1"
    device = torch.device("cuda", 0)
    start = time.monotonic()
    placement = os.getenv("VPP2_PLACEMENT", "streamed")
    if placement == "resident":
        return model_cls(cfg)
    if placement != "streamed":
        raise ValueError("VPP2_PLACEMENT must be streamed or resident")
    from accelerate import init_empty_weights
    from vpp2.models.wan21_14b.helpers import loader

    print("VPP2 loading joint2b_s100000 on CPU", flush=True)
    # These three modules are populated with strict=True and assign=True by
    # the pinned loader. Avoid initializing more than 80 GB of unused fp32
    # parameters. Keep buffers (including rotary frequencies) on real devices.
    # The policy worker is single-purpose and has not started serving yet.
    with ExitStack() as stack:
        for cls in (loader.WanVideoDiT, loader.WanTextEncoder, loader.WanImageEncoderCLIP):
            init = init_empty_weights(include_buffers=False)(cls.__init__)
            stack.enter_context(patch.object(cls, "__init__", init))
        adapter = model_cls(dict(cfg, device="cpu"))
    if any(p.is_meta for p in adapter.model.model.parameters()):
        raise RuntimeError("VPP2 checkpoint did not populate all parameters")
    print("VPP2 prefetching CPU blocks and placing other layers on GPU", flush=True)
    place_model(adapter.model.model, device)
    print(f"VPP2 ready in {time.monotonic() - start:.1f}s, {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)
    return adapter
