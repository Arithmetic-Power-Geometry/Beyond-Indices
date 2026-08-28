from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

from beyond_indices.benchmark import load_dvi
from beyond_indices.core import (
    collision_score,
    make_regime,
    matched_repeated_cv_predictions,
    paired_bootstrap_ci,
    evaluate_probs,
)

ROOT = Path(__file__).resolve().parent
TABLE_DIR = ROOT / "results" / "tables"


def simulation_audit(regime, n, alpha, beta, lam, epsilon, folds, repeats, seed):
    X, Z, y, eta = make_regime(
        n=int(n), regime=regime, alpha=float(alpha), beta=float(beta), lam=float(lam), seed=int(seed)
    )
    # The log transform is invertible for these positive simulated measurements and
    # prevents the linear audit model from being artificially misspecified for the raw pair.
    X_model = np.log(X)
    px, pz = matched_repeated_cv_predictions(
        X_model, Z, y, seed=int(seed), n_splits=int(folds), n_repeats=int(repeats), learner="logistic"
    )
    r = evaluate_probs(y, px, pz)
    return pd.DataFrame({
        "Metric": [
            "AUC raw", "AUC summary", "AUC gap", "Log loss raw", "Log loss summary",
            "Log-loss gap", "Brier raw", "Brier summary", "Brier gap", "Collision score"
        ],
        "Value": [
            r.auc_x, r.auc_z, r.pcl_auc, r.logloss_x, r.logloss_z,
            r.pcl_log, r.brier_x, r.brier_z, r.pcl_brier,
            collision_score(X, Z, eta, epsilon=float(epsilon)),
        ],
    })


def dvi_audit(summary, learner, folds, repeats, bootstrap, seed):
    d = load_dvi()
    X = d[["nasal_width_mm", "nasal_height_mm"]].to_numpy(float)
    y = d["sex_binary"].to_numpy(int)
    Z = d[["nasal_index"]].to_numpy(float) if summary == "Nasal index" else d[["nasal_type"]].to_numpy(float)
    px, pz = matched_repeated_cv_predictions(
        X, Z, y, seed=int(seed), n_splits=int(folds), n_repeats=int(repeats), learner=learner
    )
    r = evaluate_probs(y, px, pz)
    ci = paired_bootstrap_ci(y, px, pz, n_boot=int(bootstrap), seed=int(seed))
    return pd.DataFrame({
        "Metric": ["Analysis n", "AUC raw", "AUC summary", "AUC gap", "AUC gap 95% CI low", "AUC gap 95% CI high",
                   "Log-loss gap", "Log-loss gap 95% CI low", "Log-loss gap 95% CI high", "Brier gap"],
        "Value": [len(y), r.auc_x, r.auc_z, r.pcl_auc, ci["pcl_auc"][0], ci["pcl_auc"][1],
                  r.pcl_log, ci["pcl_log"][0], ci["pcl_log"][1], r.pcl_brier],
    })


def benchmark_table(name):
    mapping = {
        "Controlled regimes": "simulation_regimes.csv",
        "Compression transition": "phase_transition.csv",
        "Multistage coarsening": "multistage.csv",
        "Inherited summaries": "dvi_inherited_summaries.csv",
        "Learner robustness": "dvi_learner_robustness.csv",
        "Category encoding robustness": "dvi_category_encoding.csv",
        "Breast-cancer stress test": "breast_cancer_stress.csv",
        "Environment shift": "environment_shift.csv",
        "Compression frontier": "compression_frontier.csv",
    }
    return pd.read_csv(TABLE_DIR / mapping[name])


with gr.Blocks(title="Beyond Indices - Scientific Compression Audit Lab") as demo:
    gr.Markdown("# Beyond Indices - Scientific Compression Audit Lab\nAudit when deterministic scientific summaries preserve or erase target-relevant distinctions.")
    with gr.Tab("Simulation laboratory"):
        with gr.Row():
            regime = gr.Dropdown(["ratio_sufficient", "scale_only", "mixed", "phase_transition", "environment_shift"], value="mixed", label="Target regime")
            n = gr.Slider(300, 5000, 1200, step=100, label="Sample size")
            alpha = gr.Slider(0.1, 5, 2.0, label="Ratio coefficient")
            beta = gr.Slider(0.1, 5, 2.0, label="Scale coefficient")
        with gr.Row():
            lam = gr.Slider(0, 1, 0.5, label="Discarded-scale dependence lambda")
            epsilon = gr.Slider(0.005, 0.10, 0.02, step=0.005, label="Approximate-fibre tolerance")
            folds = gr.Slider(3, 10, 5, step=1, label="CV folds")
            repeats = gr.Slider(1, 5, 2, step=1, label="CV repeats")
            seed = gr.Number(value=2026, label="Seed")
        sim_button = gr.Button("Run simulation audit")
        sim_out = gr.Dataframe(label="Matched audit results")
        sim_button.click(simulation_audit, [regime, n, alpha, beta, lam, epsilon, folds, repeats, seed], sim_out)
    with gr.Tab("Inherited anthropometric summaries"):
        with gr.Row():
            summary = gr.Dropdown(["Nasal index", "Nasal type category"], value="Nasal index", label="Inherited summary")
            learner = gr.Dropdown(["logistic", "lda", "random_forest", "gradient_boosting"], value="logistic", label="Learner")
            d_folds = gr.Slider(5, 10, 10, step=1, label="CV folds")
            d_repeats = gr.Slider(1, 10, 5, step=1, label="CV repeats")
            bootstrap = gr.Slider(200, 5000, 1500, step=100, label="Paired bootstrap replicates")
            d_seed = gr.Number(value=2026, label="Seed")
        d_button = gr.Button("Run real-data audit")
        d_out = gr.Dataframe(label="Inherited-summary audit")
        d_button.click(dvi_audit, [summary, learner, d_folds, d_repeats, bootstrap, d_seed], d_out)
    with gr.Tab("Generated benchmark explorer"):
        table_name = gr.Dropdown(
            ["Controlled regimes", "Compression transition", "Multistage coarsening", "Inherited summaries",
             "Learner robustness", "Category encoding robustness", "Breast-cancer stress test", "Environment shift", "Compression frontier"],
            value="Inherited summaries", label="Result table")
        table_button = gr.Button("Load generated results")
        table_out = gr.Dataframe(label="Reproduced benchmark table")
        table_button.click(benchmark_table, table_name, table_out)

if __name__ == "__main__":
    demo.launch()
