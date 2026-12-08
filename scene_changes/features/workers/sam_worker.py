"""Batched frozen SAM3 text-conditioned masks. Input archives contain only RGB and prompts."""

import argparse
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sam3.model.data_misc import FindStage
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


@torch.inference_mode()
def segment(archive, dest, model, proc):
    with (
        zipfile.ZipFile(archive) as source,
        zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as out,
    ):
        info = json.loads(source.read("input.json"))
        prompts = info["prompts"]
        text = model.backbone.forward_text(prompts, device="cuda")
        labels = []
        for frame, turns in info["frames"].items():
            im = Image.open(io.BytesIO(source.read(f"{frame}.jpg"))).convert("RGB")
            im = im.rotate(-90 * turns, expand=True)
            backbone = proc.set_image(im)["backbone_out"]
            backbone.update(text)
            for start in range(0, len(prompts), 6):
                ids = torch.arange(start, min(start + 6, len(prompts)), device="cuda")
                stage = FindStage(
                    img_ids=ids * 0,
                    text_ids=ids,
                    input_boxes=None,
                    input_boxes_mask=None,
                    input_boxes_label=None,
                    input_points=None,
                    input_points_mask=None,
                )
                result = model.forward_grounding(
                    backbone_out=backbone,
                    find_input=stage,
                    geometric_prompt=model._get_dummy_prompt(len(ids)),
                    find_target=None,
                )
                scores = (
                    result["pred_logits"].sigmoid()
                    * result["presence_logit_dec"].sigmoid().unsqueeze(1)
                )[..., 0]
                keep = scores > 0.32
                batch, _ = torch.where(keep)
                if not len(batch):
                    continue
                masks = result["pred_masks"][keep][:, None]
                h, w = im.height // 3, im.width // 3
                masks = (
                    (
                        F.interpolate(
                            masks.float(), (h, w), mode="bilinear", align_corners=False
                        )[:, 0]
                        > 0
                    )
                    .cpu()
                    .numpy()
                )
                for mask, label, score in zip(
                    masks, ids[batch].tolist(), scores[keep].tolist()
                ):
                    mask = np.rot90(mask, turns)
                    if mask.sum() < 12:
                        continue
                    out.writestr(str(len(labels)), np.packbits(mask).tobytes())
                    labels.append(
                        (int(frame), prompts[label], round(score, 4), mask.shape)
                    )
        out.writestr("masks.json", json.dumps(labels))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", default="work/models/sam3.pt")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = build_sam3_image_model(
        checkpoint_path=args.weights, load_from_HF=False, eval_mode=True, bpe_path=None
    )
    proc = Sam3Processor(model)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for archive in sorted(args.input.glob("*.zip")):
            dest = args.output / archive.name
            if dest.exists():
                continue
            tmp = dest.with_suffix(".tmp")
            segment(archive, tmp, model, proc)
            os.replace(tmp, dest)
            print(archive.stem, flush=True)


if __name__ == "__main__":
    main()
