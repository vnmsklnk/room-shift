"""Score names using the registered judge and one verdict per distinct name pair."""

import json
import time
from urllib.request import Request, urlopen

from eval.io import store


def judge(names, spec, cache_path):
    known = [(a, b) for a, b in names if b and b.strip()]
    votes = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    needed = sorted({(a, b) for a, b in known if a and a.strip()})
    config = json.loads(spec.read_text())
    url = "http://127.0.0.1:8000"
    version = config.pop("vllm_version")
    instruction = config.pop("instruction")
    verified = False
    for a, b in needed:
        key = json.dumps([a, b], ensure_ascii=False)
        if votes.get(key) in ("YES", "NO"):
            continue
        if not verified:
            with urlopen(url + "/version", timeout=30) as f:
                if json.load(f)["version"] != version:
                    raise RuntimeError("vLLM version differs from the fixed judge")
            verified = True
        payload = dict(
            config,
            messages=[
                {"role": "system", "content": instruction},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"predicted name": a, "ground-truth name": b}, ensure_ascii=False
                    ),
                },
            ],
        )
        req = Request(
            url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        error = None
        for attempt in range(5):
            try:
                with urlopen(req, timeout=90) as f:
                    answer = json.load(f)["choices"][0]["message"]["content"].strip()
                if answer not in ("YES", "NO"):
                    raise ValueError("Invalid answer format")
                votes[key] = answer
                store(cache_path, votes)
                error = None
                break
            except (OSError, ValueError, KeyError, AttributeError) as exc:
                error = exc
                time.sleep(2**attempt)
        if error is not None:
            raise RuntimeError(
                "Naming unfinished. Rerun with the same cache."
            ) from error
    verdicts = [
        votes[json.dumps([a, b], ensure_ascii=False)] if a and a.strip() else "NO"
        for a, b in known
    ]
    correct = verdicts.count("YES")
    summary = {
        "N": len(known),
        "S": correct,
        "accuracy": correct / len(known) if known else None,
        "matched_without_gt_name": len(names) - len(known),
    }
    return summary, verdicts
