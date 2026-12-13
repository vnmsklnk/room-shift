# RoomShift

RoomShift detects objects that moved, disappeared, or were added between two RGB-D scans of a room. It updates the scene graph and keeps the original IDs of moved objects.

The [RoomShift technical report](docs/roomshift.md) ([PDF](docs/roomshift.pdf)) walks through object matching and scene graph updates with illustrated examples. It also presents validation results on 110 scan pairs from 3RScan.

![A cylindrical floor lamp is replaced by a lamp on a thin stand. The graph removes the old lamp and its standing-on edge, then adds a new lamp with its own edge to the same floor node.](assets/roomshift.svg)

## How it works

The **reference** provides RGB-D frames, camera poses and calibration, instance annotations, and the 3DSSG scene graph. The **revisit needs only RGB-D frames, camera poses, and calibration**. A scan-level transform from 3RScan aligns the two scans.

![RoomShift pipeline showing alignment, SAM 3 and SpaCeFormer for instance proposals, DINOv2 and RAFT for correspondence, Qwen for visual checks and naming, and the final scene graph update.](assets/pipeline.svg)

[SAM 3](https://github.com/facebookresearch/sam3) and [SpaCeFormer](https://nvlabs.github.io/SpaCeFormer/) propose object masks. [DINOv2](https://github.com/facebookresearch/dinov2) provides appearance features, [RAFT](https://github.com/princeton-vl/RAFT) provides pixel correspondences, and [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) checks objects and names additions. The graph update retains relations between unchanged nodes and recomputes relations involving changed objects.

## Run from RGB-D

Use Linux x86-64 and an NVIDIA GPU with BF16 support and a CUDA 12.8-compatible driver. Pass the directory that contains [3RScan](https://github.com/WaldJohannaU/3RScan) and [3DSSG](https://3dssg.github.io/) as `--datasets-dir`. Download [`sam3.pt`](https://huggingface.co/facebook/sam3) to `work/models/sam3.pt` and start Qwen as shown below. RoomShift downloads the remaining checkpoints on first run.

**Virtual environment**

```bash
./run_pipeline.sh --datasets-dir /path/to/datasets
```

<details>
<summary>Set up the virtual environment on Ubuntu 22.04</summary>

Install the CUDA 12.8 Toolkit for native execution.

```bash
sudo apt-get update &&
sudo apt-get install -y build-essential git jq python3.10-dev python3.10-venv &&
python3.10 -m venv .venv &&
.venv/bin/python -m pip install --upgrade pip &&
.venv/bin/python -m pip install -r requirements.txt
```

</details>

**Docker** (with NVIDIA Container Toolkit)

```bash
docker build -t roomshift . &&
docker run --rm --gpus all --network host --user "$(id -u):$(id -g)" \
    -v "/path/to/datasets:/datasets:ro" \
    -v "$PWD/work:/app/work" roomshift --datasets-dir /datasets --no-open
```

Both commands process the default scan pair. Append the reference and revisit IDs to process another pair. The main detection and relation thresholds are in [`config.yaml`](config.yaml). The `detection.minimum_source_visibility` setting controls when the detector treats an object's original location as observed when deciding whether it moved or disappeared.

<details>
<summary>Start the local Qwen server</summary>

Run this in a separate terminal and wait for the model to load. RoomShift connects to `127.0.0.1:8000`.

```bash
mkdir -p work/models/huggingface &&
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
    -v "$PWD/work/models/huggingface:/root/.cache/huggingface" \
    vllm/vllm-openai:v0.27.1 --model Qwen/Qwen3.8-27B-FP8 \
    --gpu-memory-utilization 0.65 --max-model-len 16384
```

</details>

## Outputs

Results are saved in `work/pairs/<revisit>/`.

| File | Contents |
|---|---|
| `result.json` | Scan IDs, detected changes, and both scene graphs |
| `graph-before.json` | Reference nodes and directed relations |
| `graph-after.json` | Predicted revisit nodes and directed relations |
| `viewer.html` | Offline viewer with synchronized RGB-D point clouds, 3D boxes, and RGB frames |

Boxes use reference-frame coordinates in metres and the layout `[xmin, ymin, zmin, xmax, ymax, zmax]`. Graph edges are `[subject_id, object_id, relation]`. The local `revisit_id` links a predicted object to its event.

## Validation results

The validation split covers 110 scan pairs from 47 rooms. Precision and recall use pooled event counts.

| Event | TP | FP | FN | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Moved | 99 | 837 | 63 | 10.58% | 61.11% |
| Removed | 205 | 778 | 78 | 20.85% | 72.44% |
| Added | 56 | 491 | 75 | 10.24% | 42.75% |

The naming judge accepted **37 of 56** correctly detected additions (66.07%). Across 13 relations, graph micro-F1 was **73.02%** on true-positive detector events and **72.66%** with ground-truth events. [Detailed results](eval/results.md)

Run validation with the same dependencies.

```bash
./run_pipeline.sh --eval --datasets-dir /path/to/datasets
```

With Docker, pass `--eval --datasets-dir /datasets` as the image arguments. [Evaluation setup](eval/README.md) · [Experimental protocol](eval/protocol.md)
