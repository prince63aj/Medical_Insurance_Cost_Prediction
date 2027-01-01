"""Train offline, compare paired predictions, and explicitly switch local bundles."""
import argparse
import hashlib
import io
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

import joblib
import numpy as np
import pandas as pd

from app import MODEL_PATH, load_model
from train_model import (features_and_targets, fit_bundle, read_rows, split_calibration,
                         split_rows)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def evaluate(bundle, features, targets):
    errors = np.abs(targets.to_numpy() - bundle["model"].predict(features))
    return dict(mae=float(errors.mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                coverage=float(np.mean(errors <= bundle["interval_radius"])),
                radius=float(bundle["interval_radius"]))


def eligible(report):
    fresh = report["scores"].get("validation")
    if not fresh or fresh["rows"] < 100:
        return False
    for comparison in report["scores"].values():
        old, new = comparison["active"], comparison["candidate"]
        if (new["mae"] > old["mae"] or new["rmse"] > old["rmse"]
                or new["coverage"] < .90 or new["radius"] > old["radius"]):
            return False
    return fresh["candidate"]["rmse"] <= .99 * fresh["active"]["rmse"] and fresh["active"]["rmse"] > 0


def train(extra=None, validation=None):
    active_bytes = MODEL_PATH.read_bytes()
    active = load_model(io.BytesIO(active_bytes))
    development, test = split_rows(extra_path=extra)
    sets = {"original_test": test}
    if validation:
        fresh = read_rows(validation)
        if not pd.concat([development, test]).merge(fresh).empty:
            raise ValueError("Validation rows overlap development or original test data.")
        sets["validation"] = fresh
    split = split_calibration(development)
    candidate = fit_bundle(split)
    stream = io.BytesIO()
    joblib.dump(candidate, stream)
    candidate_bytes = stream.getvalue()
    candidate = load_model(io.BytesIO(candidate_bytes))
    scores = {}
    for name, rows in sets.items():
        x, y = features_and_targets(rows)
        scores[name] = dict(rows=len(rows), active=evaluate(active, x, y),
                            candidate=evaluate(candidate, x, y))
    run_id = str(uuid4())
    report = dict(run_id=run_id, created=datetime.now(timezone.utc).isoformat(),
                  active_sha256=digest(active_bytes), candidate_sha256=digest(candidate_bytes),
                  training_rows=len(split[0]), calibration_rows=len(split[1]), scores=scores)
    report["eligible"] = eligible(report)
    payload = json.dumps(report, indent=2, allow_nan=False)
    folder = MODEL_PATH.parent / "model_runs" / run_id
    folder.mkdir(parents=True)
    (folder / "candidate.joblib").write_bytes(candidate_bytes)
    (folder / "report.json").write_text(payload, encoding="utf8")
    print(payload)


def switch(run_id, rollback=False, active=MODEL_PATH):
    root = active.parent / "model_runs"
    folder = root / str(UUID(str(run_id)))
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    if not rollback and not eligible(report):
        raise ValueError("Promotion criteria were not met.")
    source, target = ("candidate", "active") if rollback else ("active", "candidate")
    replacement = (folder / ("previous.joblib" if rollback else "candidate.joblib")).read_bytes()
    if digest(replacement) != report[target + "_sha256"]:
        raise ValueError("Replacement artifact has changed.")
    load_model(io.BytesIO(replacement))
    lock = root / "switch.lock"
    lock.mkdir()
    try:
        previous = active.read_bytes()
        if digest(previous) != report[source + "_sha256"]:
            raise ValueError("Active model has changed since evaluation.")
        if not rollback:
            (folder / "previous.joblib").write_bytes(previous)
        with tempfile.NamedTemporaryFile(dir=active.parent, delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            staged.write_bytes(replacement)
            os.replace(staged, active)
        finally:
            staged.unlink(missing_ok=True)
    finally:
        lock.rmdir()
    print("Installed", digest(replacement), "- restart the API to load this version.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("train")
    build.add_argument("--extra", type=Path)
    build.add_argument("--validation", type=Path)
    for action in ("promote", "rollback"):
        commands.add_parser(action).add_argument("run_id", type=UUID)
    args = parser.parse_args()
    if args.command == "train":
        train(args.extra, args.validation)
    else:
        switch(args.run_id, rollback=args.command == "rollback")
