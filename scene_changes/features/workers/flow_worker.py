"""Estimate forward/backward dense flow with frozen TorchVision RAFT-Large."""

import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import grid_sample
from torchvision.models.optical_flow import raft_large


@torch.inference_mode()
def extract(path, model):
    result = {}
    with zipfile.ZipFile(path) as archive:
        for i, j in json.loads(archive.read("frames.json")):
            images = []
            for key in ("a", "b"):
                with Image.open(io.BytesIO(archive.read(f"{j}-{key}.jpg"))) as im:
                    images.append(np.array(im.convert("RGB")))
            rgb = (
                torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float()
                / 127.5
                - 1
            )
            flow = model(rgb, rgb.flip(0), num_flow_updates=14)[-1]
            _, _, h, w = flow.shape
            y, x = torch.meshgrid(
                torch.arange(2, h, 4, device="cuda"),
                torch.arange(2, w, 4, device="cuda"),
                indexing="ij",
            )
            f = flow[0, :, 2::4, 2::4]
            grid = torch.stack(
                (2 * (x + f[0]) / (w - 1) - 1, 2 * (y + f[1]) / (h - 1) - 1), -1
            )
            back = grid_sample(flow[1:], grid[None], align_corners=True)[0]
            error = torch.linalg.vector_norm(f + back, dim=0)
            error[grid.abs().amax(-1) > 1] = 100.0
            packed = torch.cat((f, error[None])).permute(1, 2, 0)
            result[f"{i}_{j}"] = (
                (packed * 8).round().clamp(-32000, 32000).to(torch.int16).cpu().numpy()
            )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = raft_large()
    model.load_state_dict(
        torch.load("work/models/raft-large.pth", map_location="cpu", weights_only=True)
    )
    model.eval().cuda()
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.input.glob("*.zip")):
        dest = args.output / (path.stem + ".npz")
        if not dest.exists():
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **extract(path, model))
            os.replace(tmp, dest)
            print(path.stem, flush=True)


if __name__ == "__main__":
    main()
