import json
import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def load_data(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    pred_path = os.path.join(project_root, 'reports', 'predictions.csv')
    if not os.path.exists(feat_path) or not os.path.exists(pred_path):
        raise FileNotFoundError('features.csv or predictions.csv not found in reports/')
    feats = pd.read_csv(feat_path)
    preds = pd.read_csv(pred_path)
    return feats, preds

def prepare_sets(feats: pd.DataFrame):
    # normalized columns start with norm_
    norm_cols = [c for c in feats.columns if c.startswith('norm_')]
    X = feats[norm_cols].values
    y = (feats['label'].values).astype(int)
    return X, y

def run_baselines(X, y, preds, out_dir):
    # Train baselines using only normal samples
    X_train = X[y == 0]
    X_test = X
    y_test = y

    models = {
        'aurora_guardian': (None, 1 - preds['confidence'].values),
    }

    iso = IsolationForest(n_estimators=100, contamination=0.3, random_state=42)
    iso.fit(X_train)
    iso_scores = -iso.decision_function(X_test)  # higher = more anomalous
    models['isolation_forest'] = (iso, iso_scores)

    ocsvm = OneClassSVM(gamma='scale', nu=0.3)
    ocsvm.fit(X_train)
    oc_scores = -ocsvm.decision_function(X_test)
    models['one_class_svm'] = (ocsvm, oc_scores)

    # compute ROC and AUC and plot
    plt.figure(figsize=(8,6))
    results = {}
    for name, (_, scores) in models.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        roc_auc = auc(fpr, tpr)
        results[name] = float(roc_auc)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Comparison')
    plt.legend(loc='lower right')
    plt.grid(True)
    out_png = os.path.join(out_dir, 'roc_comparison.png')
    plt.savefig(out_png, dpi=150)

    out_json = os.path.join(out_dir, 'baseline_comparison.json')
    with open(out_json, 'w') as f:
        json.dump({'aucs': results}, f, indent=2)

    print('Baselines run complete. AUCs:', results)
    print('Plots written to', out_png)

def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    feats, preds = load_data(project_root)
    X, y = prepare_sets(feats)
    out_dir = os.path.join(project_root, 'reports')
    run_baselines(X, y, preds, out_dir)

if __name__ == '__main__':
    main()
