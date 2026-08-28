import numpy as np

from beyond_indices.benchmark import (
    dvi_inherited_summaries,
    environment_shift,
    load_dvi,
)
from beyond_indices.core import (
    make_regime,
    matched_repeated_cv_audit,
    matched_repeated_cv_predictions,
    paired_bootstrap_ci,
)


def test_ratio_sufficient_is_nearly_lossless():
    X, Z, y, _ = make_regime(n=3000, regime="ratio_sufficient", seed=2026)
    r = matched_repeated_cv_audit(np.log(X), Z, y, seed=2026, n_splits=6, n_repeats=2)
    assert abs(r.pcl_auc) < 0.01
    assert abs(r.pcl_log) < 0.02


def test_scale_only_is_lossy():
    X, Z, y, _ = make_regime(n=2500, regime="scale_only", seed=2027)
    r = matched_repeated_cv_audit(np.log(X), Z, y, seed=2026, n_splits=6, n_repeats=2)
    assert r.pcl_auc > 0.25
    assert r.pcl_log > 0.15


def test_environment_ratio_dominant_is_nearly_lossless():
    df = environment_shift(seed=2026)
    gap = float(df.loc[df["environment"] == "ratio-dominant", "pcl_auc"].iloc[0])
    assert abs(gap) < 0.01


def test_dvi_inherited_index_is_lossy_and_benchmark_stable():
    d = load_dvi()
    assert len(d) == 199
    out, _ = dvi_inherited_summaries(seed=2026, n_boot=100)
    row = out.loc[out["summary"] == "nasal-index"].iloc[0]
    assert abs(float(row["auc_raw"]) - 0.809) < 0.01
    assert abs(float(row["auc_summary"]) - 0.537) < 0.01
    assert abs(float(row["pcl_auc"]) - 0.272) < 0.01
    assert float(row["pcl_log"]) > 0.08


def test_bootstrap_interval_is_ordered():
    X, Z, y, _ = make_regime(n=800, regime="mixed", lam=0.7, seed=2028)
    px, pz = matched_repeated_cv_predictions(np.log(X), Z, y, seed=2026, n_splits=5, n_repeats=2)
    ci = paired_bootstrap_ci(y, px, pz, n_boot=250, seed=2026)
    assert ci["pcl_auc"][0] <= ci["pcl_auc"][1]
    assert ci["pcl_log"][0] <= ci["pcl_log"][1]
