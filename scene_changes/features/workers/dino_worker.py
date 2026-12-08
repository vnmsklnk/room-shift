"""Frozen DINOv2-B/14 with registers. A fixed random projection compresses patch descriptors."""

import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


@torch.inference_mode()
def extract(path, model, projection):
    result = {}
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    with zipfile.ZipFile(path) as z:
        frames = json.loads(z.read("input.json"))["frames"]
        for frame, turns in frames.items():
            im = (
                Image.open(io.BytesIO(z.read(f"{frame}.jpg")))
                .convert("RGB")
                .rotate(-90 * turns, expand=True)
            )
            shape = (392, 700) if im.height > im.width else (700, 392)
            im = np.array(im.resize(shape, Image.Resampling.BICUBIC))
            x = torch.from_numpy(im).to("cuda").permute(2, 0, 1)[None] / 255.0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = model.forward_features((x - mean) / std)[
                    :, model.num_prefix_tokens :
                ]
                feats = feats @ projection
            feat = F.normalize(feats.float(), dim=-1).reshape(
                shape[1] // 14, shape[0] // 14, -1
            )
            q = (feat * 300).round().clamp(-127, 127).to(torch.int8).cpu().numpy()
            result[frame] = np.rot90(q, turns, axes=(0, 1))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = timm.create_model(
        "vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True
    )
    model.load_state_dict(load_file("work/models/dino-base.safetensors"), strict=True)
    model.eval().cuda()
    generator = torch.Generator().manual_seed(2026)
    projection = torch.randn((model.num_features, 96), generator=generator).cuda()
    for path in sorted(args.input.glob("*.zip")):
        out = args.output / f"{path.stem}.npz"
        if out.exists():
            continue
        temp = out.with_suffix(".tmp.npz")
        np.savez(temp, **extract(path, model, projection))
        os.replace(temp, out)
        print(path.stem, flush=True)


if __name__ == "__main__":
    main()
