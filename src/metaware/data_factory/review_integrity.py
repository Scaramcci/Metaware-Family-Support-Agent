from __future__ import annotations

from hashlib import sha256
import json
from typing import Any


def review_sample_hash(sample: dict[str, Any]) -> str:
    payload = json.dumps(
        sample,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return sha256(payload.encode("utf-8")).hexdigest()
