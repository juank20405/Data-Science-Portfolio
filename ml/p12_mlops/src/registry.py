"""Experiment tracking and a model registry on plain files: what MLflow does, small enough to read in one sitting.

A *run* records what was trained: parameters, metrics, the fingerprint of the training data, the fingerprint of the
code, the seed, and the model file. The *registry* gives a run a version number and a stage (None, Staging,
Production, Archived) and keeps every change of stage with who made it and why. That history is the audit trail.
MLflow is not installed here; `deploy/tracking_mlflow.py` shows the same steps written for MLflow.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

STAGES = ("None", "Staging", "Production", "Archived")


def fingerprint_frame(frame: pd.DataFrame) -> str:
    """Twelve characters that change if any value of the table changes."""
    return hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()).hexdigest()[:12]


def fingerprint_files(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(str(p) for p in paths):
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:12]


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "runs").mkdir(parents=True, exist_ok=True)
        self.index = self.root / "registry.json"
        if not self.index.exists():
            self._write({"runs": [], "versions": [], "history": []})

    def _read(self) -> dict:
        return json.loads(self.index.read_text())

    def _write(self, state: dict) -> None:
        self.index.write_text(json.dumps(state, indent=1))

    # ---- tracking
    def log_run(self, name: str, model, params: dict, metrics: dict, data: str, code: str, seed: int, when: str) -> str:
        """Store one training run with everything needed to repeat it, and return its id."""
        state = self._read()
        run_id = f"run-{len(state['runs']) + 1:03d}"
        folder = self.root / "runs" / run_id
        folder.mkdir()
        joblib.dump(model, folder / "model.joblib")
        sha = hashlib.sha256((folder / "model.joblib").read_bytes()).hexdigest()[:12]
        state["runs"].append({"run": run_id, "name": name, "when": when, "params": params, "metrics": metrics, "data": data, "code": code,
                              "seed": seed, "model_sha": sha})
        self._write(state)
        return run_id

    def runs(self) -> pd.DataFrame:
        rows = [{"run": r["run"], "name": r["name"], "when": r["when"], **{f"param: {k}": v for k, v in r["params"].items()},
                 **r["metrics"], "data": r["data"], "code": r["code"], "seed": r["seed"]} for r in self._read()["runs"]]
        return pd.DataFrame(rows).set_index("run")

    # ---- registry
    def register(self, run_id: str, when: str, by: str) -> int:
        state = self._read()
        version = len(state["versions"]) + 1
        state["versions"].append({"version": version, "run": run_id, "stage": "None"})
        state["history"].append({"when": when, "version": version, "from": "-", "to": "None", "by": by, "why": f"registered from {run_id}"})
        self._write(state)
        return version

    def transition(self, version: int, stage: str, when: str, by: str, why: str) -> None:
        """Move a version to a stage. Promoting to Production archives the version that was there."""
        assert stage in STAGES
        state = self._read()
        for entry in state["versions"]:
            if stage == "Production" and entry["stage"] == "Production" and entry["version"] != version:
                state["history"].append({"when": when, "version": entry["version"], "from": "Production", "to": "Archived", "by": by,
                                         "why": f"replaced by version {version}"})
                entry["stage"] = "Archived"
            if entry["version"] == version:
                state["history"].append({"when": when, "version": version, "from": entry["stage"], "to": stage, "by": by, "why": why})
                entry["stage"] = stage
        self._write(state)

    def version_in(self, stage: str = "Production") -> int | None:
        found = [v["version"] for v in self._read()["versions"] if v["stage"] == stage]
        return found[-1] if found else None

    def load(self, version: int):
        run = next(v["run"] for v in self._read()["versions"] if v["version"] == version)
        return joblib.load(self.root / "runs" / run / "model.joblib")

    def lineage(self, version: int) -> dict:
        state = self._read()
        run = next(v["run"] for v in state["versions"] if v["version"] == version)
        return next(r for r in state["runs"] if r["run"] == run)

    def versions(self) -> pd.DataFrame:
        return pd.DataFrame(self._read()["versions"]).set_index("version")

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(self._read()["history"])
