"""Automatic point prompts for the same frozen SAM3 model."""

import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


@torch.inference_mode()
def segment(archive, dest, model, processor):
    with (
        zipfile.ZipFile(archive) as source,
        zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        info = json.loads(source.read("input.json"))
        labels = []
        for frame, meta in info["frames"].items():
            turns = meta["turns"]
            im = (
                Image.open(io.BytesIO(source.read(f"{frame}.jpg")))
                .convert("RGB")
                .rotate(-90 * turns, expand=True)
            )
            state = processor.set_image(im)
            h, w = (320, 180) if turns % 2 else (180, 320)
            state.update(original_height=h, original_width=w)
            nx, ny = (6, 10) if h > w else (10, 6)
            coords = np.stack(
                np.meshgrid(
                    (np.arange(nx) + 0.5) * w / nx, (np.arange(ny) + 0.5) * h / ny
                ),
                axis=-1,
            ).reshape(-1, 1, 2)
            focused = np.array(meta["seeds"]).reshape(-1, 2)
            for _ in range(turns):
                focused = np.column_stack((1 - focused[:, 1], focused[:, 0]))
            coords = np.concatenate((coords, (focused * [w, h])[:, None, :]))
            candidates = []
            for pts in np.array_split(coords, max(1, int(np.ceil(len(coords) / 24)))):
                masks, scores, _ = model.predict_inst(
                    state,
                    point_coords=pts,
                    point_labels=np.ones(pts.shape[:2]),
                    multimask_output=True,
                )
                for mask, score in zip(masks.reshape(-1, h, w), scores.ravel()):
                    if score < 0.83:
                        continue
                    mask = mask > 0
                    if 25 < mask.sum() < 0.65 * h * w:
                        small = mask[::4, ::4]
                        candidates.append((score, mask, small, small.sum()))
            kept = []
            for score, mask, small, area in sorted(candidates, key=lambda x: -x[0]):
                if any(
                    np.sum(other & small) > 0.78 / (1 + 0.78) * (area + b)
                    for other, b in kept
                ):
                    continue
                kept.append((small, area))
                mask = np.rot90(mask, turns)
                out.writestr(str(len(labels)), np.packbits(mask).tobytes())
                labels.append(
                    (int(frame), "object", round(float(score), 4), mask.shape)
                )
        out.writestr("masks.json", json.dumps(labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    model = build_sam3_image_model(
        checkpoint_path="work/models/sam3.pt",
        load_from_HF=False,
        eval_mode=True,
        enable_inst_interactivity=True,
        bpe_path=None,
    )
    proc = Sam3Processor(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for archive in sorted(args.input.glob("*.zip")):
            dest = args.output / archive.name
            if dest.exists():
                continue
            segment(archive, dest.with_suffix(".tmp"), model, proc)
            os.replace(dest.with_suffix(".tmp"), dest)
            print(archive.stem, flush=True)


if __name__ == "__main__":
    main()
