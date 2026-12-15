"""Classify locally cached main images against the ImageNet instrument classes."""

import hashlib
import sqlite3
import sys
from pathlib import Path

from aislepilot.catalog_quality import INDEX, ROOT


def audit(folder, model=ROOT / "mobilenetv2.onnx"):
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    if (
        hashlib.sha256(model.read_bytes()).hexdigest()
        != "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5"
    ):
        raise ValueError("MobileNetV2-12 checksum")
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    with sqlite3.connect(INDEX) as db:
        for path in folder.glob("*._AC_.jpg"):
            with Image.open(path) as image:
                pixels = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.float32) / 255
            x = ((pixels - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)
            logits = session.run(None, {session.get_inputs()[0].name: x[None].astype("float32")})[
                0
            ].ravel()
            scores = np.exp(logits - logits.max())
            i = int(scores.argmax())
            confidence = float(scores[i] / scores.sum())
            label = {402: "guitar", 546: "guitar", 889: "violin"}.get(i, f"imagenet-{i}")
            url = "https://m.media-amazon.com/images/I/" + path.name
            db.execute("insert or replace into images values(?,?,?)", (url, label, confidence))
            print(path.name, label, round(confidence, 3))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
