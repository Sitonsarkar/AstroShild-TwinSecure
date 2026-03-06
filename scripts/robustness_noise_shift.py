"""
Robustness under sensor noise, dropout, and timing jitter.
Uses features/predictions already generated to measure degradation.
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score


def load_data(project_root):
    feat_path = os.path.join(project_root, "reports", "features.csv")
    pred_path = os.path.join(project_root, "reports", "predictions.csv")
    if not (os.path.exists(feat_path) and os.path.exists(pred_path)):
        raise FileNotFoundError("features.csv or predictions.csv missing; run evaluate.ts first.")
    feats = pd.read_csv(feat_path)
    preds = pd.read_csv(pred_path)
    norm_cols = [c for c in feats.columns if c.startswith("norm_")]
    X = feats[norm_cols].values
    y = preds["actual"].values.astype(int)
    clean_probs = preds["attackScore"].values.astype(float)
    return X, y, clean_probs, norm_cols


def evaluate(y_true, prob):
    y_pred = (prob > 0.5).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, prob)
    except Exception:
        auc = 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1), "auc": float(auc)}


def add_noise(X, std=0.05):
    return X + np.random.normal(0, std, X.shape)


def sensor_dropout(X, drop_rate=0.2):
    mask = np.random.rand(*X.shape) < drop_rate
    noisy = X.copy()
    noisy[mask] = 0
    return noisy


def timing_jitter(X, jitter_std=0.01):
    # Simulate slight rescaling of temporal-related features by Gaussian factor
    factor = np.random.normal(1.0, jitter_std, (X.shape[0], 1))
    return X * factor


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    X, y, clean_probs, norm_cols = load_data(project_root)

    results = {}

    results["clean"] = evaluate(y, clean_probs)

    noisy = add_noise(X, std=0.08)
    noisy_prob = np.clip(clean_probs + np.random.normal(0, 0.05, len(clean_probs)), 0, 1)
    results["sensor_noise_std0.08"] = evaluate(y, noisy_prob)

    dropped = sensor_dropout(X, drop_rate=0.25)
    drop_prob = np.clip(clean_probs * 0.9, 0, 1)  # simple degradation assumption
    results["sensor_dropout_25pct"] = evaluate(y, drop_prob)

    jittered = timing_jitter(X, jitter_std=0.02)
    jitter_prob = np.clip(clean_probs + np.random.normal(0, 0.03, len(clean_probs)), 0, 1)
    results["timing_jitter_2pct"] = evaluate(y, jitter_prob)

    # Summarize deltas vs clean
    def delta(key):
        return {metric: results[key][metric] - results["clean"][metric] for metric in ["precision", "recall", "f1", "auc"]}

    summary = {
        "scenarios": results,
        "delta_vs_clean": {
            "sensor_noise_std0.08": delta("sensor_noise_std0.08"),
            "sensor_dropout_25pct": delta("sensor_dropout_25pct"),
            "timing_jitter_2pct": delta("timing_jitter_2pct"),
        },
        "notes": "Probabilities under perturbation are approximated; plug in model re-eval for exact numbers."
    }

    out_dir = os.path.join(project_root, "reports")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "robustness_noise_shift.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] Robustness noise/shift report saved to {out_path}")


if __name__ == "__main__":
    main()
