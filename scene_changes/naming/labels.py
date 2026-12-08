"""Name already detected Added objects from their own RGB observations."""

import base64
import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor

from scene_changes.data import alignment
from scene_changes.local_model import MODEL, VLLM_VERSION, cached_reply, category
from scene_changes.naming.views import view_archive
from scene_changes.paths import WORK

PROMPT = """These are photographs of one indoor scene. The red rectangle in each photograph marks the same target in different views. Its projection may also include background, supporting furniture or occluders. Identify the individual item that consistently occupies the marked volume. Give its ordinary short English inventory category, usually one noun, or a short compound if necessary. Omit colour, material, location, count, brand and incidental detail. Choose the most recognizable common name supported by the images. If you genuinely cannot identify any item, return unknown."""
HINT = """ An earlier detector tentatively suggested the following label: {}. Check it against the photographs; keep, simplify or replace it according to the visible object."""
PARAMETERS = {
    "model": MODEL,
    "temperature": 0,
    "top_p": 1,
    "seed": 2026,
    "max_tokens": 48,
    "chat_template_kwargs": {"enable_thinking": False},
    "structured_outputs": {
        "json": {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
            "additionalProperties": False,
        }
    },
}


def ask(pictures, hint):
    text = PROMPT + (HINT.format(json.dumps(hint)) if hint is not None else "")
    digest = hashlib.sha256(
        json.dumps([text, PARAMETERS, VLLM_VERSION], sort_keys=True).encode()
    )
    for data in pictures:
        digest.update(hashlib.sha256(data).digest())
    folder = WORK / "object-names"
    folder.mkdir(exist_ok=True)
    target = folder / (digest.hexdigest() + ".json")
    if target.is_file():
        return json.loads(target.read_bytes())
    content = [{"type": "text", "text": text}]
    for data in pictures:
        url = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        content.append({"type": "image_url", "image_url": {"url": url}})
    payload = dict(PARAMETERS, messages=[{"role": "user", "content": content}])
    return cached_reply(target, payload, category, timeout=240)


def label_pair(pair, methods):
    ref, rev = pair["reference"], pair["revisit"]
    alignment(ref, rev)
    events = pair["events"]
    added = [e for e in events if e["type"] == "added"]
    result = {m: {} for m in methods}
    if added:
        with zipfile.ZipFile(view_archive(ref, rev, added)) as z:
            views = json.loads(z.read("frames.json"))
            tasks = []
            for e in added:
                k = str(e["revisit_id"])
                n = len(views[k])
                if not n:
                    continue
                full = [z.read(f"{k}/{i}-full.jpg") for i in range(n)]
                crop = [z.read(f"{k}/{i}-crop.jpg") for i in range(n)]
                for method in methods:
                    images = {
                        "full": full,
                        "guided": full[:2] + crop[:1],
                    }[method]
                    tasks.append(
                        (method, k, images, e["name"] if method == "guided" else None)
                    )

            def classify(task):
                method, k, images, hint = task
                return method, k, ask(images, hint)

            with ThreadPoolExecutor(4) as threads:
                for method, k, name in threads.map(classify, tasks):
                    if name != "unknown":
                        result[method][k] = name
    return {
        m: dict(
            pair,
            events=[
                dict(e, name=names.get(str(e["revisit_id"]), e["name"]))
                if e["type"] == "added"
                else e
                for e in events
            ],
        )
        for m, names in result.items()
    }
