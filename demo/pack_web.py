# ruff: noqa: E501
"""Wrap the binary files as text, because some page hosts refuse unknown file types. Run after export_web.py."""

import base64
import json
from pathlib import Path

WEB = Path(__file__).parent / "web"
(WEB.parent / "build").mkdir(exist_ok=True)
for src, dst in (("net.bin", "weights.json"), ("mp/pose_landmarker_lite.task", "mp/reader.json")):
    (WEB / dst).write_text(json.dumps(base64.b64encode((WEB / src).read_bytes()).decode()))
    (WEB / src).rename(WEB.parent / "build" / Path(src).name)
