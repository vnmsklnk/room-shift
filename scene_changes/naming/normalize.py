"""Text-only control. Shorten existing category labels without access to the photographs."""

import hashlib
import json

from scene_changes.local_model import VLLM_VERSION, cached_reply, category
from scene_changes.naming.labels import PARAMETERS
from scene_changes.paths import WORK

PROMPT = """Normalize this indoor inventory label to the ordinary short English noun for the object that is actually named. Drop colour, material, location and incidental descriptive modifiers. Keep words essential to identify the everyday category. Do not invent a different object or infer it from context. Keep an already simple common name. If the input is generic, keep its meaning generic."""


def shorten(label):
    key = hashlib.sha256(
        json.dumps([PROMPT, label, PARAMETERS, VLLM_VERSION], sort_keys=True).encode()
    ).hexdigest()
    directory = WORK / "short-names"
    directory.mkdir(exist_ok=True)
    file = directory / (key + ".json")
    if file.exists():
        return json.loads(file.read_bytes())
    payload = dict(
        PARAMETERS,
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(label)},
        ],
    )
    return cached_reply(file, payload, category, timeout=160)
