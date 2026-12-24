"""Wrap ``build/net.bin`` and MediaPipe's ``build/pose_landmarker_lite.task`` as text for the page.

Some page hosts refuse unknown file types. Run after export_web.py.
"""

import base64
import json
from pathlib import Path

HERE = Path(__file__).parent
for src, dst in (("net.bin", "weights.json"), ("pose_landmarker_lite.task", "mp/reader.json")):
    text = base64.b64encode((HERE / "build" / src).read_bytes()).decode()
    (HERE / "web" / dst).write_text(json.dumps(text))
