"""Generate frozen SpaCeFormer instance masks on RGB-D point clouds."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from warpconvnet.models.spaceformer import (
    build_spaceformer,
    load_spaceformer_checkpoint,
)


class TorchFlashAttention:
    """The variable-length FlashAttention kernel shipped with the pinned PyTorch build."""

    @staticmethod
    def flash_attn_varlen_qkvpacked_func(
        qkv,
        cu_seqlens,
        max_seqlen,
        dropout_p=0.0,
        softmax_scale=None,
        window_size=(-1, -1),
    ):
        q, k, v = qkv.unbind(1)
        return torch.ops.aten._flash_attention_forward(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p,
            False,
            False,
            scale=softmax_scale,
            window_size_left=window_size[0],
            window_size_right=window_size[1],
        )[0]


@torch.inference_mode()
def segment(model, archive, out):
    with np.load(archive) as f:
        xyz = torch.from_numpy(f["xyz"]).float().cuda()
        rgb = torch.from_numpy(f["rgb"]).float().cuda()
    lo = xyz.amin(0)
    hi = xyz.amax(0)
    center = (lo + hi) * 0.5
    center[2] = lo[2]
    data = dict(
        coord=xyz - center,
        feat=rgb / 127.5 - 1,
        offset=torch.tensor([0, len(xyz)], dtype=torch.int32, device="cuda"),
        grid_size=0.02,
    )
    output = model(data)
    scores = output["logit"][0].softmax(-1)[:, 0]
    masks = output["mask"][0].T
    if masks.shape != (len(scores), len(xyz)):
        raise ValueError(f"Unexpected mask shape {masks.shape}")
    binary = masks > 0
    count = binary.sum(1)
    conf = (masks.sigmoid() * binary).sum(1) / count.clamp_min(1)
    stable = (masks > 1).sum(1) / (masks > -1).sum(1).clamp_min(1)
    ids = torch.where((count >= 12) & (count < 0.85 * len(xyz)))[0]
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        mask=np.packbits(binary[ids].cpu().numpy(), axis=1),
        scores=scores[ids].cpu().numpy(),
        quality=conf[ids].cpu().numpy(),
        stability=stable[ids].cpu().numpy(),
        features=output["clip_feat"][0][ids].half().cpu().numpy(),
    )
    os.replace(tmp, out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    args = parser.parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)
    from warpconvnet.nn.functional import flash_attn_utils
    from warpconvnet.nn.modules import attention

    if attention.flash_attn is None:
        attention.flash_attn = flash_attn_utils.flash_attn = TorchFlashAttention
    torch.manual_seed(197)
    model = build_spaceformer(device=torch.device("cuda"))
    missing, unexpected = load_spaceformer_checkpoint(model, str(args.weights))
    if missing or unexpected:
        raise RuntimeError(f"Incompatible checkpoint: {missing}, {unexpected}")
    model.eval()
    for p in sorted(args.inputs.glob("*.npz")):
        dest = args.outputs / p.name
        if not dest.exists():
            segment(model, p, dest)
            print(p.stem, flush=True)


if __name__ == "__main__":
    main()
