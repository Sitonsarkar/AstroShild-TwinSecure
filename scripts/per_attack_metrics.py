import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_fscore_support


def load_inputs(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    pred_path = os.path.join(project_root, 'reports', 'predictions.csv')
    if not os.path.exists(feat_path) or not os.path.exists(pred_path):
        raise FileNotFoundError('features.csv or predictions.csv not found in reports/')
    feats = pd.read_csv(feat_path)
    preds = pd.read_csv(pred_path)
    return feats, preds


def per_attack_metrics(feats: pd.DataFrame, preds: pd.DataFrame, out_dir: str):
    # align by row order
    assert len(feats) == len(preds), 'features and predictions row count mismatch'
    merged = feats.copy()
    merged['predicted'] = preds['predicted']
    merged['confidence'] = preds['confidence']
    merged['attackScore'] = preds['attackScore']

    attack_types = sorted([s for s in merged['scenario'].unique() if s != 'normal'])
    results = {}

    plt.figure(figsize=(8, 6))

    for attack in attack_types:
        subset = merged[merged['scenario'].isin([attack, 'normal'])]
        y_true = (subset['label'].values).astype(int)
        y_pred = subset['predicted'].values.astype(int)
        scores = subset['attackScore'].values.astype(float)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())

        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)

        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = float(auc(fpr, tpr))

        results[attack] = {
            'counts': {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'total': int(len(subset))},
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'auc': roc_auc,
        }

        plt.plot(fpr, tpr, label=f"{attack} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Per-Attack ROC Curves')
    plt.legend(loc='lower right')
    plt.grid(True)

    png_path = os.path.join(out_dir, 'per_attack_roc.png')
    plt.savefig(png_path, dpi=150)

    json_path = os.path.join(out_dir, 'per_attack_metrics.json')
    with open(json_path, 'w') as f:
        json.dump({'per_attack': results}, f, indent=2)

    return json_path, png_path


if __name__ == '__main__':
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    feats, preds = load_inputs(project_root)
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    json_path, png_path = per_attack_metrics(feats, preds, out_dir)
    print('Per-attack metrics written to', json_path)
    print('ROC plot written to', png_path)
