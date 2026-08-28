from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(frozen=True)
class AuditResult:
    auc_x: float
    auc_z: float
    pcl_auc: float
    logloss_x: float
    logloss_z: float
    pcl_log: float
    brier_x: float
    brier_z: float
    pcl_brier: float


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def make_regime(n=1200, regime="mixed", alpha=2.0, beta=2.0, lam=0.5, seed=2026):
    """Generate positive primary measurements and a deterministic ratio summary."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 1.0, n)
    s = rng.normal(0.0, 1.0, n)
    x1 = np.exp((s + r) / 2.0)
    x2 = np.exp((s - r) / 2.0)
    ratio = np.log(x1 / x2)  # exactly r up to numerical precision
    scale = np.log(x1 * x2)  # exactly s up to numerical precision
    if regime == "ratio_sufficient":
        eta = sigmoid(alpha * ratio)
    elif regime == "scale_only":
        eta = sigmoid(beta * scale)
    elif regime == "mixed":
        eta = sigmoid(alpha * ratio + beta * lam * scale)
    elif regime == "phase_transition":
        eta = sigmoid(alpha * ratio + beta * lam * scale)
    elif regime == "environment_shift":
        eta = sigmoid(alpha * (1.0 - lam) * ratio + beta * lam * scale)
    else:
        raise ValueError(f"Unknown regime: {regime}")
    y = rng.binomial(1, eta)
    return np.c_[x1, x2], ratio[:, None], y.astype(int), eta


def learner_factory(name="logistic", seed=2026):
    name = name.lower().replace(" ", "_")
    if name in {"logistic", "logistic_regression"}:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=4000, random_state=seed)),
        ])
    if name in {"lda", "linear_discriminant"}:
        return Pipeline([("scaler", StandardScaler()), ("clf", LinearDiscriminantAnalysis())])
    if name in {"linear_svm", "svm"}:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="linear", probability=True, random_state=seed)),
        ])
    if name in {"random_forest", "rf"}:
        return RandomForestClassifier(n_estimators=120, min_samples_leaf=3, random_state=seed, n_jobs=1)
    if name in {"gradient_boosting", "gb"}:
        return GradientBoostingClassifier(random_state=seed)
    raise ValueError(f"Unknown learner: {name}")


def repeated_oof_predictions(X, y, *, seed=2026, n_splits=10, n_repeats=3, learner="logistic"):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    scores = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=float)
    base = learner_factory(learner, seed)
    for tr, te in cv.split(X, y):
        model = clone(base)
        model.fit(X[tr], y[tr])
        scores[te] += model.predict_proba(X[te])[:, 1]
        counts[te] += 1.0
    if np.any(counts == 0):
        raise RuntimeError("Out-of-fold aggregation left observations unpredicted")
    return scores / counts


def matched_repeated_cv_predictions(X, Z, y, *, seed=2026, n_splits=10, n_repeats=3, learner="logistic"):
    X = np.asarray(X, dtype=float)
    Z = np.asarray(Z, dtype=float)
    y = np.asarray(y, dtype=int)
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    sx = np.zeros(len(y), dtype=float)
    sz = np.zeros(len(y), dtype=float)
    counts = np.zeros(len(y), dtype=float)
    for split_id, (tr, te) in enumerate(cv.split(X, y)):
        mx = learner_factory(learner, seed + split_id)
        mz = learner_factory(learner, seed + split_id)
        mx.fit(X[tr], y[tr])
        mz.fit(Z[tr], y[tr])
        sx[te] += mx.predict_proba(X[te])[:, 1]
        sz[te] += mz.predict_proba(Z[te])[:, 1]
        counts[te] += 1.0
    return sx / counts, sz / counts


def evaluate_probs(y, px, pz):
    y = np.asarray(y, dtype=int)
    eps = 1e-12
    px = np.clip(np.asarray(px, dtype=float), eps, 1 - eps)
    pz = np.clip(np.asarray(pz, dtype=float), eps, 1 - eps)
    auc_x = roc_auc_score(y, px)
    auc_z = roc_auc_score(y, pz)
    ll_x = log_loss(y, px)
    ll_z = log_loss(y, pz)
    br_x = brier_score_loss(y, px)
    br_z = brier_score_loss(y, pz)
    return AuditResult(
        auc_x=float(auc_x),
        auc_z=float(auc_z),
        pcl_auc=float(auc_x - auc_z),
        logloss_x=float(ll_x),
        logloss_z=float(ll_z),
        pcl_log=float(ll_z - ll_x),
        brier_x=float(br_x),
        brier_z=float(br_z),
        pcl_brier=float(br_z - br_x),
    )


def matched_repeated_cv_audit(X, Z, y, *, seed=2026, n_splits=10, n_repeats=3, learner="logistic"):
    px, pz = matched_repeated_cv_predictions(
        X, Z, y, seed=seed, n_splits=n_splits, n_repeats=n_repeats, learner=learner
    )
    return evaluate_probs(y, px, pz)


def paired_bootstrap_ci(y, px, pz, *, n_boot=2000, seed=2026, alpha=0.05):
    """Paired subject bootstrap for observed AUC, log-loss, and Brier gaps."""
    y = np.asarray(y, dtype=int)
    px = np.asarray(px, dtype=float)
    pz = np.asarray(pz, dtype=float)
    rng = np.random.default_rng(seed)
    vals = {"pcl_auc": [], "pcl_log": [], "pcl_brier": []}
    n = len(y)
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if np.unique(yy).size < 2:
            continue
        r = evaluate_probs(yy, px[idx], pz[idx])
        vals["pcl_auc"].append(r.pcl_auc)
        vals["pcl_log"].append(r.pcl_log)
        vals["pcl_brier"].append(r.pcl_brier)
    out = {}
    for key, arr in vals.items():
        a = np.asarray(arr, dtype=float)
        out[key] = (
            float(np.quantile(a, alpha / 2)),
            float(np.quantile(a, 1 - alpha / 2)),
        )
    return out


def plug_in_binary_mi(y, q, bins=20):
    """Quantile-binned plug-in mutual information; diagnostic only."""
    y = np.asarray(y, dtype=int)
    q = np.asarray(q, dtype=float)
    edges = np.unique(np.quantile(q, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    b = np.digitize(q, edges[1:-1], right=False)
    joint = np.zeros((2, len(edges) - 1), float)
    for yy, bb in zip(y, b):
        joint[yy, bb] += 1
    joint /= joint.sum()
    py = joint.sum(1, keepdims=True)
    pb = joint.sum(0, keepdims=True)
    denom = py @ pb
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log(joint[mask] / denom[mask])))


def collision_score(X, Z, eta, epsilon=0.02, quantile=True):
    """Exploratory approximate-fibre collision score for a scalar continuous summary."""
    z = np.asarray(Z, dtype=float).reshape(-1)
    eta = np.asarray(eta, dtype=float)
    X = np.asarray(X, dtype=float)
    eps = epsilon * (np.quantile(z, 0.95) - np.quantile(z, 0.05)) if quantile else epsilon
    order = np.argsort(z)
    z, eta, X = z[order], eta[order], X[order]
    vals = []
    j = 0
    for i in range(len(z)):
        if j < i + 1:
            j = i + 1
        while j < len(z) and z[j] - z[i] <= eps:
            j += 1
        if j > i + 1:
            de = np.abs(eta[i + 1:j] - eta[i])
            dx = np.linalg.norm(X[i + 1:j] - X[i], axis=1)
            vals.extend((de * dx).tolist())
    return float(np.mean(vals)) if vals else 0.0
