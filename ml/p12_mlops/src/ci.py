"""Run a GitHub Actions workflow file on this machine, as far as that is possible without GitHub.

The workflow in `deploy/ci.yml` is the file a repository would carry. GitHub did not run it. This runner reads the
same file and executes, in order, every step that is a Python command; it reports the steps it cannot run here
(checking out the repository, installing packages, building and pushing a container image) as "not run here" instead
of pretending. What it measures is therefore the testing, training and gating part of a release, not the whole.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import pandas as pd
import yaml

RUNNABLE = ("python ",)


def run_workflow(path: str, cwd: str, env: dict) -> pd.DataFrame:
    workflow = yaml.safe_load(open(path))
    rows, failed = [], False
    for job_name, job in workflow["jobs"].items():
        for step in job["steps"]:
            name, command = step.get("name") or step.get("uses"), step.get("run")
            if command is None or not command.startswith(RUNNABLE):
                rows.append({"job": job_name, "step": name, "status": "not run here", "seconds": None, "last line": ""})
                continue
            if failed:
                rows.append({"job": job_name, "step": name, "status": "skipped", "seconds": None, "last line": ""})
                continue
            start = time.perf_counter()
            done = subprocess.run([sys.executable] + command.split()[1:], cwd=cwd, env={**os.environ, **env}, capture_output=True, text=True)
            lines = [line for line in re.sub(r"\x1b\[[0-9;]*m", "", done.stdout + done.stderr).strip().splitlines() if line.strip()]   # without colour codes
            failed = done.returncode != 0
            rows.append({"job": job_name, "step": name, "status": "failed" if failed else "passed", "seconds": time.perf_counter() - start,
                         "last line": lines[-1][:110] if lines else ""})
    return pd.DataFrame(rows)
