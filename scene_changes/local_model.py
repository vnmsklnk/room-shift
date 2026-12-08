"""Talk to the vision-language model on this machine and cache validated replies."""

import json
import os
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "Qwen/Qwen3.8-27B-FP8"
VLLM_VERSION = "0.27.1"
BASE_URL = "http://127.0.0.1:8000"


def completion(payload, timeout):
    request = Request(
        BASE_URL + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)["choices"][0]


def cached_reply(path, payload, parse, *, timeout, attempts=4):
    if path.exists():
        return json.loads(path.read_bytes())
    for attempt in range(attempts):
        try:
            reply = parse(completion(payload, timeout))
            break
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            if attempt + 1 == attempts:
                raise
            time.sleep(2**attempt)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(reply, handle, ensure_ascii=False)
        temporary = Path(handle.name)
    try:
        # Keep the first published decision if two processes requested the same view.
        try:
            os.link(temporary, path)
        except FileExistsError:
            return json.loads(path.read_bytes())
        return reply
    finally:
        temporary.unlink()


def category(choice):
    name = json.loads(choice["message"]["content"])["name"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Empty name")
    return " ".join(name.lower().strip(" .").split())
