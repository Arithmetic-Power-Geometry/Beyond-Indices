"""One-command reproducibility entry point for Beyond Indices."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"


def _run_function(name: str, seed: int = 2026, seeded: bool = True) -> None:
    arg = repr(seed) if seeded else ""
    code = f"from beyond_indices.benchmark import {name}; {name}({arg})"
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    print(f"[reproduce] {name}", flush=True)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)


def _read_csv_records(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        records = []
        for row in csv.DictReader(handle):
            converted = {}
            for key, value in row.items():
                if value is None:
                    converted[key] = None
                    continue
                text = value.strip()
                if text == "":
                    converted[key] = ""
                    continue
                try:
                    converted[key] = int(text)
                    continue
                except ValueError:
                    pass
                try:
                    converted[key] = float(text)
                    continue
                except ValueError:
                    converted[key] = text
            records.append(converted)
        return records


def main(seed: int = 2026) -> None:
    RESULTS.mkdir(exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    steps = [
        ("conceptual_fibres", False),
        ("theory_pipeline", False),
        ("simulation_regimes", True),
        ("phase_transition", True),
        ("multistage_simulation", True),
        ("dvi_learner_robustness", True),
        ("dvi_category_encoding_robustness", True),
        ("breast_cancer_stress", True),
        ("environment_shift", True),
        ("frontier", True),
        # Run the largest paired-bootstrap workload last.
        ("dvi_inherited_summaries", True),
    ]
    # Benchmark families write to distinct output files, so they can be reproduced concurrently.
    # Keeping a small worker pool shortens end-to-end runtime without changing any seeds,
    # folds, models, or numerical definitions.
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            executor.submit(_run_function, name=name, seed=seed, seeded=seeded): name
            for name, seeded in steps
        }
        for future in as_completed(futures):
            name = futures[future]
            future.result()
            print(f"[reproduce] finished {name}", flush=True)

    table_map = {
        "simulation": "simulation_regimes.csv",
        "phase": "phase_transition.csv",
        "multistage": "multistage.csv",
        "dvi_inherited_summaries": "dvi_inherited_summaries.csv",
        "dvi_multistage": "dvi_multistage.csv",
        "dvi_learner_robustness": "dvi_learner_robustness.csv",
        "dvi_category_encoding": "dvi_category_encoding.csv",
        "breast_cancer": "breast_cancer_stress.csv",
        "environment": "environment_shift.csv",
        "frontier": "compression_frontier.csv",
    }
    summary = {key: _read_csv_records(TABLES / filename) for key, filename in table_map.items()}
    with (RESULTS / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print("[reproduce] complete", flush=True)


if __name__ == "__main__":
    main()
