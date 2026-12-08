"""Allowed 3RScan inputs. All poses map optical camera coordinates to world metres."""

import io
import json
import subprocess
import zipfile

import cv2
import numpy as np

from scene_changes.paths import DATA

STATIC = {
    "wall",
    "floor",
    "ceiling",
    "window",
    "windowsill",
    "door frame",
    "pillar",
    "beam",
    "stair",
    "stairs",
    "socket",
    "switch",
    "baseboard",
}
COMMON = (
    "chair",
    "table",
    "armchair",
    "stool",
    "sofa",
    "shelf",
    "cabinet",
    "bin",
    "box",
    "bag",
    "basket",
    "pillow",
    "blanket",
    "lamp",
    "plant",
    "picture",
    "book",
    "bottle",
    "cup",
    "clothes",
    "shoes",
    "toy",
    "monitor",
    "decoration",
    "household object",
    "furniture",
    "appliance",
    "container",
)


def rooms():
    fields = "[.[] | {reference,type,scans:[.scans[] | {reference,transform}]}]"
    return json.loads(
        subprocess.check_output(["jq", "-c", fields, DATA / "3RScan.json"])
    )


def pairs(split):
    return [
        (room["reference"], scan["reference"])
        for room in rooms()
        if room["type"] == split
        for scan in room["scans"]
    ]


def alignment(ref, rev):
    for room in rooms():
        if room["reference"] == ref:
            for scan in room["scans"]:
                if scan["reference"] == rev:
                    return (
                        np.asarray(scan["transform"], dtype=np.float64).reshape(4, 4).T
                    )
    raise ValueError(f"Unknown directed pair: {ref} -> {rev}")


def reference(ref, geometry=True):
    if ref not in {r["reference"] for r in rooms()}:
        raise ValueError(f"{ref} is not a reference scan")
    meta = json.loads((DATA / ref / "semseg.v2.json").read_text())
    names = {int(s["id"]): s["label"].strip().lower() for s in meta["segGroups"]}
    if not geometry:
        return names
    with (DATA / ref / "labels.instances.annotated.v2.ply").open("rb") as f:
        props = []
        section = None
        for line in f:
            fields = line.decode().split()
            if fields[:1] == ["element"]:
                section = fields[1]
                if section == "vertex":
                    count = int(fields[2])
            if section == "vertex" and fields[0] == "property":
                props.append(fields[-1])
            if fields[0] == "end_header":
                break
        points = np.loadtxt(
            f,
            max_rows=count,
            usecols=[props.index(x) for x in ("x", "y", "z", "objectId")],
        )
        faces = np.loadtxt(f, usecols=(1, 2, 3), dtype=np.int32, ndmin=2)
    xyz, ids = points[:, :3], points[:, 3].astype(int)
    # Large planar triangles may have far-apart vertices. Sample their interiors.
    corners = xyz[faces]
    area = (
        np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
            axis=1,
        )
        * 0.5
    )
    same_id = np.all(ids[faces] == ids[faces[:, 0], None], axis=1)
    rng = np.random.default_rng(42)
    which = np.repeat(
        np.arange(len(faces)),
        np.minimum(400, np.floor(area / 0.001 + rng.random(len(area))).astype(int))
        * same_id,
    )
    u, v = rng.random((2, len(which)))
    u = np.sqrt(u)
    w = np.column_stack((1 - u, u * (1 - v), u * v))
    extra = np.einsum("ni,nij->nj", w, corners[which])
    return names, np.vstack((xyz, extra)), np.r_[ids, ids[faces[which, 0]]]


class Sequence:
    def __init__(self, scan):
        self.zip = zipfile.ZipFile(DATA / scan / "sequence.zip")
        self.info = dict(
            line.split(" = ", 1)
            for line in self.zip.read("_info.txt").decode().splitlines()
            if " = " in line
        )
        self.kd, self.kc = [
            self.matrix(key)[:3, :3] for key in ("DepthIntrinsic", "ColorIntrinsic")
        ]
        self.ed, self.ec = [
            self.matrix(key) for key in ("DepthExtrinsic", "ColorExtrinsic")
        ]
        self.count = int(self.info["m_frames.size"])
        self.depth_shape = tuple(
            int(self.info["m_depth" + axis]) for axis in ("Height", "Width")
        )
        self.rgb_shape = tuple(
            int(self.info["m_color" + axis]) for axis in ("Height", "Width")
        )
        self.scale = float(self.info["m_depthShift"])

    def matrix(self, key):
        return np.fromstring(self.info["m_calibration" + key], sep=" ").reshape(4, 4)

    def raw(self, frame, suffix):
        return self.zip.read(f"frame-{frame:06d}.{suffix}")

    def pose(self, frame):
        return np.loadtxt(io.BytesIO(self.raw(frame, "pose.txt")))

    def depth(self, frame):
        data = np.frombuffer(self.raw(frame, "depth.pgm"), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_UNCHANGED).astype(np.float32) / self.scale

    def color(self, frame):
        return cv2.imdecode(
            np.frombuffer(self.raw(frame, "color.jpg"), np.uint8), cv2.IMREAD_COLOR
        )

    def frames(self, step, limit):
        return np.unique(
            np.linspace(
                0,
                self.count - 1,
                min(limit, max(1, (self.count + step - 1) // step)),
                dtype=int,
            )
        )


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def project(points, k):
    return points[:, :2] / points[:, 2, None].clip(0.0001) * k.diagonal()[:2] + k[:2, 2]


def unproject(uv, z, k):
    return np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2] * z[:, None], z))


def clockwise_turns(pose):
    # Choose the closest upright orientation using projected world gravity.
    right, down = -pose[2, :2]
    return (
        (1 if right > 0 else 3) if abs(right) > abs(down) else (0 if down >= 0 else 2)
    )


def sam_frames(seq):
    return seq.frames(9, 40)


def write_sam_input(ref, rev, dest):
    names = reference(ref, False)
    seq = Sequence(rev)
    a = alignment(ref, rev)
    prompts = sorted(set(COMMON) | (set(names.values()) - STATIC - {""}))
    with zipfile.ZipFile(dest, "w") as archive:
        manifest = {"prompts": prompts, "frames": {}}
        for frame in sam_frames(seq):
            pose = a @ seq.pose(frame) @ seq.ec
            if not np.isfinite(pose).all():
                continue
            manifest["frames"][str(frame)] = clockwise_turns(pose)
            archive.writestr(f"{frame}.jpg", seq.raw(frame, "color.jpg"))
        archive.writestr("input.json", json.dumps(manifest))
    seq.zip.close()
