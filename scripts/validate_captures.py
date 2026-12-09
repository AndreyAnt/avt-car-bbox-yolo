"""Run the production single-image pipeline on the four recorded captures.

Uses supplied local weights and files; never downloads test images or weights.
The fixture includes manually reviewed identity labels and exact reference
boxes. On other inference hardware, small numeric differences may need review.
"""
import argparse
import asyncio
from collections import Counter, defaultdict
import gc
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/crop_captures.json"


async def validate(args):
    fixture = json.loads(FIXTURE.read_text())
    weights = args.weights.resolve()
    if weights.name != "yolov8n.pt" or not weights.is_file():
        raise ValueError("--weights must point to an existing yolov8n.pt")
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != fixture["model_sha256"]:
        raise ValueError("Model weights differ from the recorded reference")
    sources = []
    for row in fixture["images"]:
        folder = args.captures_root.resolve() / row["capture"]
        if row["geometry"] == "partial_preview":
            folder /= "previews_desktop"
        path = folder / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(path)
        sources.append(path)

    # app.py loads this fixed filename. Resolve all paths before changing cwd.
    os.chdir(weights.parent)
    sys.path.insert(0, str(ROOT))
    from fastapi import UploadFile
    import app

    predict = app.model.predict
    calls = []

    def cpu_predict(*positional, **kwargs):
        kwargs.update(device="cpu", verbose=False)
        source = kwargs.get("source")
        calls.append({"classes": kwargs.get("classes"), "imgsz": kwargs.get("imgsz"),
                      "shape": list(source.shape)})
        return predict(*positional, **kwargs)

    app.model.predict = cpu_predict
    report = {"app_version": app.APP_VERSION, "model_sha256": digest,
              "versions": {name: importlib.metadata.version(name)
                           for name in ("ultralytics", "torch", "numpy", "Pillow")},
              "options": app.DetectionOptions().model_dump(), "images": []}
    totals = defaultdict(Counter)
    started = time.monotonic()
    for index, (row, path) in enumerate(zip(fixture["images"], sources), 1):
        calls.clear()
        upload = UploadFile(filename=row["filename"], file=io.BytesIO(path.read_bytes()))
        result = await app.detect(file=upload, options=app.DetectionOptions(shot_type=row["shot_type"]))
        await upload.close()
        if row["shot_type"] == "other":
            matched = (result["status"] == "skipped" and result["skip_reason"] == "other"
                       and result["image_size"] is None and not calls)
            totals[row["capture"]]["skipped"] += 1
        else:
            compact = {key: result[key] for key in ("bbox_xyxy", "confidence", "wraps_x")}
            matched = (compact == row["expected"] and result["image_size"] ==
                       {"w": row["width"], "h": row["height"]})
            totals[row["capture"]]["exteriors"] += 1
            # Reuse an audited label only when the selected bbox is identical.
            if matched and row["expected_correct_identity"]:
                totals[row["capture"]]["audited_correct_identity"] += 1
        totals[row["capture"]]["exact_reference_matches"] += int(matched)
        report["images"].append({"capture": row["capture"], "filename": row["filename"],
                                 "scene": row["scene"], "shot_type": row["shot_type"],
                                 "matches_reference": matched, "calls": list(calls), "result": result})
        if index % 10 == 0 or not matched:
            print(f"{index}/{len(sources)} {row['capture']} {row['scene']}: match={matched}", flush=True)
        gc.collect()
    report.update(seconds=time.monotonic()-started, summary=dict(totals))
    args.output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"seconds": report["seconds"], "summary": report["summary"]}, indent=2))
    return all(row["matches_reference"] for row in report["images"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-root", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.environ.setdefault("MPLBACKEND", "Agg")
    raise SystemExit(0 if asyncio.run(validate(args)) else 1)


if __name__ == "__main__":
    main()
