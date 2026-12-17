#!/usr/bin/env python3
"""Describe images with the PRH Sec 5.1 captioner bundle (galilai-group/prh-proof).

Reads JSON from stdin: {"images": [{"mime": "...", "base64": "..."}, ...], "mean_observations": bool}
Writes JSON to stdout: {"captions": [...], "mean_observations": bool}

When mean_observations is true and len(images) > 1, rotated embeddings are averaged before decode
(frames / multiple observations of one scene; paper Sec 5.1).
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True, help="captioner.pt from prh-proof")
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    images = payload.get("images") or []
    mean_obs = bool(payload.get("mean_observations")) and len(images) > 1
    if not images:
        json.dump({"captions": [], "mean_observations": False}, sys.stdout)
        return 0

    try:
        from prh.captioner import Captioner
    except ImportError:
        print(
            "Install prh-proof in the MCP venv: pip install -e /path/to/prh-proof",
            file=sys.stderr,
        )
        return 2

    captioner = Captioner.load(args.bundle)
    paths: list[Path] = []
    try:
        for i, item in enumerate(images):
            raw = base64.b64decode(item.get("base64") or "")
            suffix = ".png"
            mime = (item.get("mime") or "").lower()
            if "jpeg" in mime or "jpg" in mime:
                suffix = ".jpg"
            elif "webp" in mime:
                suffix = ".webp"
            fd, name = tempfile.mkstemp(suffix=suffix, prefix=f"localai-prh-{i}-")
            paths.append(Path(name))
            with open(fd, "wb") as f:
                f.write(raw)

        with __import__("torch").no_grad():
            z = captioner.rotate([str(p) for p in paths])
            if mean_obs:
                z = z.mean(0, keepdim=True)
                caps = captioner.caption(z)
            else:
                caps = captioner([str(p) for p in paths])
    finally:
        for p in paths:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass

    json.dump({"captions": caps, "mean_observations": mean_obs}, sys.stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())