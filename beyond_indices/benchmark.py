from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .core import (
    collision_score,
    make_regime,
    matched_repeated_cv_audit,
    matched_repeated_cv_predictions,
    paired_bootstrap_ci,
    learner_factory,
)

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
DATA = ROOT / "data"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


def _savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.pdf")
    plt.savefig(FIG / f"{name}.png", dpi=180)
    plt.close()


def simulation_regimes(seed=2026):
    rows = []
    regimes = [
        ("ratio-sufficient", "ratio_sufficient", 0.0),
        ("mixed-0.25", "mixed", 0.25),
        ("mixed-0.50", "mixed", 0.50),
        ("mixed-0.75", "mixed", 0.75),
        ("scale-only", "scale_only", 1.0),
    ]
    for i, (label, regime, lam) in enumerate(regimes):
        X, Z, y, eta = make_regime(n=1200, regime=regime, lam=lam, seed=seed + i)
        Xmodel = np.log(X)
        px, pz = matched_repeated_cv_predictions(Xmodel, Z, y, seed=seed, n_splits=10, n_repeats=2)
        r = matched_repeated_cv_audit(Xmodel, Z, y, seed=seed, n_splits=10, n_repeats=2)
        ci = paired_bootstrap_ci(y, px, pz, n_boot=300, seed=seed + i)
        rows.append({
            "regime": label,
            "lambda": lam,
            "auc_raw": r.auc_x,
            "auc_summary": r.auc_z,
            "pcl_auc": r.pcl_auc,
            "pcl_auc_low": ci["pcl_auc"][0],
            "pcl_auc_high": ci["pcl_auc"][1],
            "pcl_log": r.pcl_log,
            "pcl_brier": r.pcl_brier,
            "collision": collision_score(X, Z, eta),
        })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "simulation_regimes.csv", index=False)
    return df


def phase_transition(seed=2026):
    rows = []
    for lam in np.linspace(0, 1, 11):
        vals = []
        for rep in range(3):
            X, Z, y, eta = make_regime(
                n=800, regime="phase_transition", lam=float(lam), seed=seed + rep + int(lam * 1000)
            )
            r = matched_repeated_cv_audit(np.log(X), Z, y, seed=seed, n_splits=5, n_repeats=2)
            vals.append((r.pcl_auc, r.pcl_log, collision_score(X, Z, eta)))
        a = np.asarray(vals)
        rows.append([lam, *a.mean(0), *a.std(0, ddof=1)])
    df = pd.DataFrame(
        rows,
        columns=["lambda", "pcl_auc_mean", "pcl_log_mean", "collision_mean", "pcl_auc_sd", "pcl_log_sd", "collision_sd"],
    )
    df.to_csv(TAB / "phase_transition.csv", index=False)
    plt.figure(figsize=(6.6, 4.3))
    plt.plot(df["lambda"], df["pcl_auc_mean"], marker="o", label="AUC gap")
    plt.plot(df["lambda"], df["pcl_log_mean"], marker="s", label="log-loss gap")
    plt.xlabel("Discarded scale dependence $\\lambda$")
    plt.ylabel("Observed compression loss")
    plt.legend()
    _savefig("phase_transition")
    return df


def multistage_simulation(seed=2026):
    X, Z, y, eta = make_regime(n=1400, regime="ratio_sufficient", seed=seed)
    z = Z[:, 0]
    rows = []
    for k in [2, 3, 4, 5, 8]:
        q = np.quantile(z, np.linspace(0, 1, k + 1)[1:-1])
        Z2 = np.digitize(z, q)[:, None].astype(float)
        r1 = matched_repeated_cv_audit(np.log(X), Z, y, seed=seed, n_splits=6, n_repeats=2)
        r2 = matched_repeated_cv_audit(Z, Z2, y, seed=seed, n_splits=6, n_repeats=2)
        rt = matched_repeated_cv_audit(np.log(X), Z2, y, seed=seed, n_splits=6, n_repeats=2)
        rows.append({"categories": k, "raw_to_ratio_log": r1.pcl_log, "ratio_to_category_log": r2.pcl_log, "raw_to_category_log": rt.pcl_log})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "multistage.csv", index=False)
    plt.figure(figsize=(6.4, 4.2))
    plt.plot(df["categories"], df["raw_to_ratio_log"], marker="o", label="raw to ratio")
    plt.plot(df["categories"], df["ratio_to_category_log"], marker="s", label="ratio to category")
    plt.plot(df["categories"], df["raw_to_category_log"], marker="^", label="raw to category")
    plt.xlabel("Number of ratio categories")
    plt.ylabel("Observed log-loss gap")
    plt.legend()
    _savefig("multistage")
    return df


def load_dvi():
    df = pd.read_csv(DATA / "ranchi_nasal_morphometry.csv")
    df["sex_binary"] = (df["sex"].astype(str).str.upper() == "M").astype(int)
    plausible = df["nasal_width_mm"].between(20, 70) & df["nasal_height_mm"].between(20, 70)
    d = df.loc[plausible].copy()
    d["nasal_index"] = 100.0 * d["nasal_width_mm"] / d["nasal_height_mm"]
    d["nasal_type"] = np.select(
        [d["nasal_index"] < 70, d["nasal_index"] < 85], [0, 1], default=2
    ).astype(int)
    return d


def dvi_inherited_summaries(seed=2026, n_boot=1000):
    d = load_dvi()
    X = d[["nasal_width_mm", "nasal_height_mm"]].to_numpy(float)
    y = d["sex_binary"].to_numpy(int)
    reps = {
        "nasal-index": d[["nasal_index"]].to_numpy(float),
        "nasal-type-category": d[["nasal_type"]].to_numpy(float),
    }
    rows = []
    for i, (name, Z) in enumerate(reps.items()):
        px, pz = matched_repeated_cv_predictions(X, Z, y, seed=seed, n_splits=10, n_repeats=10)
        r = matched_repeated_cv_audit(X, Z, y, seed=seed, n_splits=10, n_repeats=10)
        ci = paired_bootstrap_ci(y, px, pz, n_boot=n_boot, seed=seed + i)
        rows.append({
            "summary": name,
            "n": len(y),
            "auc_raw": r.auc_x,
            "auc_summary": r.auc_z,
            "pcl_auc": r.pcl_auc,
            "pcl_auc_low": ci["pcl_auc"][0],
            "pcl_auc_high": ci["pcl_auc"][1],
            "logloss_raw": r.logloss_x,
            "logloss_summary": r.logloss_z,
            "pcl_log": r.pcl_log,
            "pcl_log_low": ci["pcl_log"][0],
            "pcl_log_high": ci["pcl_log"][1],
            "brier_raw": r.brier_x,
            "brier_summary": r.brier_z,
            "pcl_brier": r.pcl_brier,
        })
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "dvi_inherited_summaries.csv", index=False)

    # stage-specific audit: continuous NI -> conventional category
    Z1 = d[["nasal_index"]].to_numpy(float)
    Z2 = d[["nasal_type"]].to_numpy(float)
    rr = matched_repeated_cv_audit(Z1, Z2, y, seed=seed, n_splits=10, n_repeats=10)
    stage = pd.DataFrame([{
        "stage": "nasal-index-to-type",
        "auc_index": rr.auc_x,
        "auc_category": rr.auc_z,
        "auc_additional_loss": rr.pcl_auc,
        "logloss_additional_loss": rr.pcl_log,
        "brier_additional_loss": rr.pcl_brier,
    }])
    stage.to_csv(TAB / "dvi_multistage.csv", index=False)

    plt.figure(figsize=(6.5, 4.2))
    yerr = np.vstack([out["pcl_auc"] - out["pcl_auc_low"], out["pcl_auc_high"] - out["pcl_auc"]])
    plt.errorbar(out["summary"], out["pcl_auc"], yerr=yerr, fmt="o", capsize=5)
    plt.axhline(0, linewidth=1)
    plt.ylabel("Observed AUC compression gap (95% paired bootstrap CI)")
    plt.xticks(rotation=10)
    _savefig("dvi_inherited_summaries")
    return out, stage


def dvi_category_encoding_robustness(seed=2026):
    """Sensitivity of the nasal-type audit to ordinal versus one-hot category encoding."""
    d = load_dvi()
    X = d[["nasal_width_mm", "nasal_height_mm"]].to_numpy(float)
    y = d["sex_binary"].to_numpy(int)
    ordinal = d[["nasal_type"]].to_numpy(float)
    one_hot = np.eye(3, dtype=float)[d["nasal_type"].to_numpy(int)]
    rows = []
    for name, Z in [("ordinal", ordinal), ("one-hot", one_hot)]:
        r = matched_repeated_cv_audit(X, Z, y, seed=seed, n_splits=10, n_repeats=10)
        rows.append({
            "encoding": name,
            "auc_raw": r.auc_x,
            "auc_category": r.auc_z,
            "auc_gap": r.pcl_auc,
            "logloss_gap": r.pcl_log,
            "brier_gap": r.pcl_brier,
        })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "dvi_category_encoding.csv", index=False)
    return df


def dvi_learner_robustness(seed=2026):
    d = load_dvi()
    X = d[["nasal_width_mm", "nasal_height_mm"]].to_numpy(float)
    Z = d[["nasal_index"]].to_numpy(float)
    y = d["sex_binary"].to_numpy(int)
    rows = []
    # Linear learners use the same 10-fold/10-repeat plan as the primary DVI audit.
    # Nonlinear sensitivity learners use three repeats to limit compute while preserving paired folds.
    repeat_plan = {"logistic": 10, "lda": 10, "random_forest": 3, "gradient_boosting": 3}
    for learner in ["logistic", "lda", "random_forest", "gradient_boosting"]:
        r = matched_repeated_cv_audit(
            X, Z, y, seed=seed, n_splits=10, n_repeats=repeat_plan[learner], learner=learner
        )
        rows.append({"learner": learner, "auc_raw": r.auc_x, "auc_index": r.auc_z, "auc_gap": r.pcl_auc, "logloss_gap": r.pcl_log, "brier_gap": r.pcl_brier})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "dvi_learner_robustness.csv", index=False)
    return df


def _fold_clean_wdbc_predictions(X, y, summary_name, *, seed=2026, n_splits=10, n_repeats=2):
    """Matched OOF predictions with all summary construction confined to training folds."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    px = np.zeros(len(y), dtype=float)
    pz = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=float)
    for split_id, (tr, te) in enumerate(cv.split(X, y)):
        # Raw learner receives untransformed measurements; its own pipeline fits scaling on training data only.
        mx = learner_factory("logistic", seed + split_id)
        mx.fit(X[tr], y[tr])
        px[te] += mx.predict_proba(X[te])[:, 1]

        if summary_name == "mean-radius-only":
            Ztr = X[tr][:, [0]]
            Zte = X[te][:, [0]]
        else:
            scaler = StandardScaler().fit(X[tr])
            Xtr_s = scaler.transform(X[tr])
            Xte_s = scaler.transform(X[te])
            if summary_name == "mean-composite":
                Ztr = Xtr_s.mean(axis=1)[:, None]
                Zte = Xte_s.mean(axis=1)[:, None]
            elif summary_name == "magnitude-index":
                Ztr = np.linalg.norm(Xtr_s, axis=1)[:, None]
                Zte = np.linalg.norm(Xte_s, axis=1)[:, None]
            elif summary_name == "binned-composite":
                # Thresholds are prespecified on the training-fold standardized mean composite.
                Ztr = np.digitize(Xtr_s.mean(axis=1), [-0.5, 0.5])[:, None].astype(float)
                Zte = np.digitize(Xte_s.mean(axis=1), [-0.5, 0.5])[:, None].astype(float)
            else:
                raise ValueError(f"Unknown WDBC summary: {summary_name}")

        mz = learner_factory("logistic", seed + split_id)
        mz.fit(Ztr, y[tr])
        pz[te] += mz.predict_proba(Zte)[:, 1]
        counts[te] += 1.0
    if np.any(counts == 0):
        raise RuntimeError("Fold-clean WDBC audit left observations unpredicted")
    return px / counts, pz / counts


def breast_cancer_stress(seed=2026, n_boot=400):
    d = load_breast_cancer()
    X, y = d.data, d.target
    summary_names = ["mean-composite", "magnitude-index", "mean-radius-only", "binned-composite"]
    rows = []
    for i, name in enumerate(summary_names):
        px, pz = _fold_clean_wdbc_predictions(X, y, name, seed=seed, n_splits=10, n_repeats=2)
        from .core import evaluate_probs
        r = evaluate_probs(y, px, pz)
        ci = paired_bootstrap_ci(y, px, pz, n_boot=n_boot, seed=seed + i)
        rows.append({
            "summary": name,
            "dimension": 1,
            "auc_raw": r.auc_x,
            "auc_summary": r.auc_z,
            "pcl_auc": r.pcl_auc,
            "pcl_auc_low": ci["pcl_auc"][0],
            "pcl_auc_high": ci["pcl_auc"][1],
            "pcl_log": r.pcl_log,
            "pcl_brier": r.pcl_brier,
        })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "breast_cancer_stress.csv", index=False)
    plt.figure(figsize=(6.7, 4.2))
    plt.bar(df["summary"], df["pcl_auc"])
    plt.ylabel("Observed AUC compression gap")
    plt.xticks(rotation=20, ha="right")
    _savefig("breast_cancer_stress")
    return df

def environment_shift(seed=2026):
    rows = []
    for i, (env, lam) in enumerate([("ratio-dominant", 0.05), ("mixed", 0.50), ("scale-dominant", 0.95)]):
        X, Z, y, eta = make_regime(n=1200, regime="environment_shift", lam=lam, seed=seed + i)
        Xmodel = np.log(X)
        px, pz = matched_repeated_cv_predictions(Xmodel, Z, y, seed=seed, n_splits=6, n_repeats=2)
        r = matched_repeated_cv_audit(Xmodel, Z, y, seed=seed, n_splits=6, n_repeats=2)
        ci = paired_bootstrap_ci(y, px, pz, n_boot=300, seed=seed + i)
        rows.append({
            "environment": env, "lambda": lam, "auc_raw": r.auc_x, "auc_summary": r.auc_z,
            "pcl_auc": r.pcl_auc, "pcl_auc_low": ci["pcl_auc"][0], "pcl_auc_high": ci["pcl_auc"][1],
            "pcl_log": r.pcl_log,
        })
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "environment_shift.csv", index=False)
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(df["environment"], df["pcl_auc"], marker="o")
    plt.axhline(0, linewidth=1)
    plt.ylabel("Observed AUC compression gap")
    _savefig("environment_shift")
    return df


def _frontier_oof_predictions(X, y, representation, *, seed=2026, n_splits=10, n_repeats=2):
    """Fold-clean OOF probabilities for a candidate WDBC representation."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    probs = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=float)
    for split_id, (tr, te) in enumerate(cv.split(X, y)):
        if representation.startswith("raw-"):
            k = int(representation.split("-")[1].replace("D", ""))
            Ztr, Zte = X[tr, :k], X[te, :k]
        elif representation.startswith("first-"):
            k = int(representation.split("-")[1].replace("D", ""))
            Ztr, Zte = X[tr, :k], X[te, :k]
        else:
            scaler = StandardScaler().fit(X[tr])
            Xtr_s, Xte_s = scaler.transform(X[tr]), scaler.transform(X[te])
            if representation == "mean-composite-1D":
                Ztr, Zte = Xtr_s.mean(1)[:, None], Xte_s.mean(1)[:, None]
            elif representation == "binned-composite-1D":
                Ztr = np.digitize(Xtr_s.mean(1), [-0.5, 0.5])[:, None].astype(float)
                Zte = np.digitize(Xte_s.mean(1), [-0.5, 0.5])[:, None].astype(float)
            else:
                raise ValueError(f"Unknown frontier representation: {representation}")
        model = learner_factory("logistic", seed + split_id)
        model.fit(Ztr, y[tr])
        probs[te] += model.predict_proba(Zte)[:, 1]
        counts[te] += 1.0
    if np.any(counts == 0):
        raise RuntimeError("Frontier audit left observations unpredicted")
    return probs / counts


def frontier(seed=2026):
    from sklearn.metrics import roc_auc_score
    d = load_breast_cancer()
    X = d.data
    y = d.target
    reps = [
        ("raw-30D", 30),
        ("first-10D", 10),
        ("first-5D", 5),
        ("first-2D", 2),
        ("mean-composite-1D", 1),
        ("binned-composite-1D", 1),
    ]
    raw_probs = _frontier_oof_predictions(X, y, "raw-30D", seed=seed)
    raw_auc = roc_auc_score(y, raw_probs)
    rows = []
    for name, dim in reps:
        probs = _frontier_oof_predictions(X, y, name, seed=seed)
        auc = roc_auc_score(y, probs)
        rows.append({"representation": name, "dimension": dim, "auc": auc, "pcl_auc": raw_auc - auc})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "compression_frontier.csv", index=False)
    plt.figure(figsize=(6.3, 4.2))
    plt.scatter(df["dimension"], df["pcl_auc"])
    offsets = {
        "raw-30D": (-28, 6),
        "first-10D": (-28, 7),
        "first-5D": (-18, -13),
        "first-2D": (8, 8),
        "mean-composite-1D": (8, -14),
        "binned-composite-1D": (8, -10),
    }
    for _, row in df.iterrows():
        plt.annotate(
            row["representation"],
            (row["dimension"], row["pcl_auc"]),
            xytext=offsets.get(row["representation"], (6, 6)),
            textcoords="offset points",
            fontsize=8,
        )
    plt.xscale("log")
    plt.xlabel("Representation dimension (log scale)")
    plt.ylabel("Observed AUC compression gap")
    _savefig("compression_frontier")
    return df

def conceptual_fibres():
    x1 = np.linspace(0.5, 2.5, 160)
    x2 = np.linspace(0.5, 2.5, 160)
    A, B = np.meshgrid(x1, x2)
    R = A / B
    plt.figure(figsize=(5.8, 4.8))
    cs = plt.contour(A, B, R, levels=[0.6, 0.8, 1.0, 1.2, 1.5])
    plt.clabel(cs, inline=True, fontsize=8)
    plt.xlabel("$X_1$")
    plt.ylabel("$X_2$")
    plt.title("Compression fibres for $g(X)=X_1/X_2$")
    _savefig("compression_fibres")


def theory_pipeline():
    fig, ax = plt.subplots(figsize=(8.2, 2.2))
    ax.axis("off")
    labels = ["Raw measurements $X$", "Summary $g(X)$", "Equivalence fibres", "Target collisions", "Predictive loss"]
    xs = np.linspace(0.08, 0.92, len(labels))
    for x, label in zip(xs, labels):
        ax.text(x, 0.5, label, ha="center", va="center", bbox=dict(boxstyle="round,pad=.35", fc="white"))
    for a, b in zip(xs[:-1], xs[1:]):
        ax.annotate("", xy=(b - 0.08, 0.5), xytext=(a + 0.08, 0.5), arrowprops=dict(arrowstyle="->"))
    _savefig("theory_pipeline")


def run_all(seed=2026):
    """Regenerate every reported table, figure, and summary with a fixed seed."""
    import os
    import subprocess
    import sys

    # Isolate benchmark families so repeated numerical-library workloads cannot accumulate
    # thread-pool state across experiments. The largest DVI bootstrap runs last.
    steps = [
        "conceptual_fibres",
        "theory_pipeline",
        "simulation_regimes",
        "phase_transition",
        "multistage_simulation",
        "dvi_learner_robustness",
        "dvi_category_encoding_robustness",
        "breast_cancer_stress",
        "environment_shift",
        "frontier",
        "dvi_inherited_summaries",
    ]
    no_seed = {"conceptual_fibres", "theory_pipeline"}
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"})
    for fn in steps:
        print(f"[reproduce] {fn}", flush=True)
        arg = "" if fn in no_seed else repr(seed)
        code = f"from beyond_indices.benchmark import {fn}; {fn}({arg})"
        subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, env=env)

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
    out = {key: pd.read_csv(TAB / filename).to_dict("records") for key, filename in table_map.items()}
    with open(ROOT / "results" / "summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    run_all()
