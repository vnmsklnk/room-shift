"""Extract object-scale DINOv2 CLS and pooled patch descriptors without fitting any weights."""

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
def extract(file, dest, model):
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    with zipfile.ZipFile(file) as z:
        meta = json.loads(z.read("inventory.json"))
        paths = [p for p in z.namelist() if p.endswith(".jpg")]
        features = np.zeros((len(meta["boxes"]), 3, 1536), np.float16)
        for start in range(0, len(paths), 48):
            images = [
                np.array(Image.open(io.BytesIO(z.read(p))).convert("RGB"))
                for p in paths[start : start + 48]
            ]
            x = torch.from_numpy(np.stack(images)).to("cuda").permute(0, 3, 1, 2) / 255
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_features((x - mean) / std)
            cls = F.normalize(h[:, 0].float(), dim=-1)
            tok = h[:, model.num_prefix_tokens :].float()
            patch = F.normalize(tok.mean(1), dim=-1)
            f = torch.cat((cls, patch), dim=-1).cpu().numpy()
            for p, values in zip(paths[start : start + 48], f):
                i, j = map(int, p[:-4].split("-"))
                features[i, j] = values
    with dest.open("wb") as out:
        np.savez_compressed(
            out,
            features=features,
            boxes=meta["boxes"],
            keys=meta["keys"],
            names=meta["names"],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = timm.create_model(
        "vit_base_patch14_reg4_dinov2.lvd142m", pretrained=False, dynamic_img_size=True
    )
    model.load_state_dict(load_file("work/models/dino-base.safetensors"), strict=True)
    model = model.cuda().eval()
    paths = sorted(args.input.glob("*.zip"))
    for file in paths:
        dest = args.output / (file.stem + ".npz")
        if dest.exists():
            continue
        tmp = dest.with_suffix(".tmp")
        extract(file, tmp, model)
        os.replace(tmp, dest)
        print(file.stem, flush=True)


if __name__ == "__main__":
    main()
