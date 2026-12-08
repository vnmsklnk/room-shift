"""Segment proposed image rectangles using the fixed SAM3 interactive decoder."""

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
def segment(archive, dest, model, proc):
    with (
        zipfile.ZipFile(archive) as source,
        zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        records = []
        for frame, data in json.loads(source.read("frames.json")).items():
            turns = data["turns"]
            im = (
                Image.open(io.BytesIO(source.read(f"{frame}.jpg")))
                .convert("RGB")
                .rotate(-90 * turns, expand=True)
            )
            state = proc.set_image(im)
            h, w = im.height // 3, im.width // 3
            state.update(original_height=h, original_width=w)
            for label, rect in data["targets"]:
                box = np.asarray(rect, dtype="f") * [w, h, w, h]
                masks, scores, _ = model.predict_inst(
                    state, box=box.astype("f")[None], multimask_output=True
                )
                masks = masks.reshape(-1, h, w) > 0
                scores = np.asarray(scores).reshape(-1)
                scores = scores.copy()
                for i, m in enumerate(masks):
                    y, x = np.where(m)
                    if len(x) < 8:
                        scores[i] = -1
                        continue
                    b = np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])
                    inter = np.maximum(
                        0, np.minimum(b[2:], box[2:]) - np.maximum(b[:2], box[:2])
                    ).prod()
                    union = (b[2:] - b[:2]).prod() + (box[2:] - box[:2]).prod() - inter
                    scores[i] = 0.60 * scores[i] + 0.40 * inter / max(1.0, union)
                i = int(scores.argmax())
                m = np.rot90(masks[i], turns)
                if scores[i] > 0.37:
                    out.writestr(str(len(records)), np.packbits(m).tobytes())
                    records.append(
                        (int(frame), label, round(float(scores[i]), 4), m.shape)
                    )
        out.writestr("masks.json", json.dumps(records))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = build_sam3_image_model(
        checkpoint_path="work/models/sam3.pt",
        load_from_HF=False,
        eval_mode=True,
        enable_inst_interactivity=True,
        bpe_path=None,
    )
    proc = Sam3Processor(model)
    files = sorted(args.input.glob("*.zip"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for file in files:
            target = args.output / file.name
            if target.exists():
                continue
            tmp = target.with_suffix(".tmp")
            segment(file, tmp, model, proc)
            os.replace(tmp, target)
            print(file.stem, flush=True)


if __name__ == "__main__":
    main()
