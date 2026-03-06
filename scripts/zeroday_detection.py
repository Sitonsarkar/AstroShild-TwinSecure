"""
Zero-Day Attack Detection: OOD detection + Isolation Forest
Identifies previously unseen attack patterns
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.covariance import EllipticEnvelope
from scipy.spatial.distance import mahalanobis


def load_dataset(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    df = pd.read_csv(feat_path)
    norm_cols = [c for c in df.columns if c.startswith('norm_')]
    X = df[norm_cols].values
    y = df['label'].values
    return X, y


def isolation_forest_ood(X, contamination=0.1):
    """Isolation Forest for anomaly detection"""
    iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    anomaly_labels = iso.fit_predict(X)
    anomaly_scores = -iso.score_samples(X)
    
    return {
        'method': 'isolation_forest',
        'anomalies': int((anomaly_labels == -1).sum()),
        'anomaly_rate': float((anomaly_labels == -1).sum() / len(X)),
        'mean_anomaly_score': float(np.mean(anomaly_scores)),
        'max_anomaly_score': float(np.max(anomaly_scores)),
        'scores': anomaly_scores.tolist()
    }


def mahalanobis_ood(X, y):
    """Mahalanobis distance for OOD detection"""
    # Train on normal data
    X_normal = X[y == 0]
    
    mean = np.mean(X_normal, axis=0)
    cov = np.cov(X_normal.T)
    cov_inv = np.linalg.pinv(cov)
    
    maha_dists = []
    for x in X:
        diff = x - mean
        dist = np.sqrt(diff @ cov_inv @ diff.T)
        maha_dists.append(dist)
    
    maha_dists = np.array(maha_dists)
    threshold = np.percentile(maha_dists[y == 0], 95)  # 95th percentile on normal data
    
    return {
        'method': 'mahalanobis_distance',
        'threshold_95th_percentile': float(threshold),
        'outliers': int((maha_dists > threshold).sum()),
        'outlier_rate': float((maha_dists > threshold).sum() / len(X)),
        'mean_distance': float(np.mean(maha_dists)),
        'std_distance': float(np.std(maha_dists)),
        'distances': maha_dists.tolist()
    }


def elliptic_envelope_ood(X, contamination=0.1):
    """Gaussian covariance estimation for OOD"""
    # support_fraction helps avoid covariance instability warnings
    ee = EllipticEnvelope(contamination=contamination, random_state=42, support_fraction=0.75)
    ood_labels = ee.fit_predict(X)
    ood_scores = -ee.mahalanobis(X)
    
    return {
        'method': 'elliptic_envelope',
        'outliers': int((ood_labels == -1).sum()),
        'outlier_rate': float((ood_labels == -1).sum() / len(X)),
        'mean_score': float(np.mean(ood_scores)),
        'max_score': float(np.max(ood_scores)),
        'scores': ood_scores.tolist()
    }


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    X, y = load_dataset(project_root)
    
    print('=== Zero-Day Attack Detection (OOD Detection) ===\n')
    
    results = {}
    
    print('[1/3] Isolation Forest...')
    results['isolation_forest'] = isolation_forest_ood(X, contamination=0.15)
    print(f"   Anomalies detected: {results['isolation_forest']['anomalies']}")
    print(f"   Anomaly rate: {results['isolation_forest']['anomaly_rate']:.2%}\n")
    
    print('[2/3] Mahalanobis Distance...')
    results['mahalanobis'] = mahalanobis_ood(X, y)
    print(f"   Outliers detected: {results['mahalanobis']['outliers']}")
    print(f"   Outlier rate: {results['mahalanobis']['outlier_rate']:.2%}\n")
    
    print('[3/3] Elliptic Envelope...')
    results['elliptic_envelope'] = elliptic_envelope_ood(X, contamination=0.15)
    print(f"   Outliers detected: {results['elliptic_envelope']['outliers']}")
    print(f"   Outlier rate: {results['elliptic_envelope']['outlier_rate']:.2%}\n")
    
    # Ensemble OOD voting
    iso_scores = np.array(results['isolation_forest']['scores'])
    maha_scores = np.array(results['mahalanobis']['distances'])
    ee_scores = np.array(results['elliptic_envelope']['scores'])
    
    # Normalize and combine
    iso_norm = (iso_scores - np.min(iso_scores)) / (np.max(iso_scores) - np.min(iso_scores) + 1e-10)
    maha_norm = (maha_scores - np.min(maha_scores)) / (np.max(maha_scores) - np.min(maha_scores) + 1e-10)
    ee_norm = (ee_scores - np.min(ee_scores)) / (np.max(ee_scores) - np.min(ee_scores) + 1e-10)
    
    ensemble_ood_score = (iso_norm + maha_norm + ee_norm) / 3.0
    ood_threshold = np.percentile(ensemble_ood_score[y == 0], 95)
    ood_detections = (ensemble_ood_score > ood_threshold).sum()
    
    results['ensemble_ood'] = {
        'method': 'ensemble_voting',
        'threshold': float(ood_threshold),
        'detections': int(ood_detections),
        'detection_rate': float(ood_detections / len(X))
    }
    
    print(f'[Ensemble] Zero-day candidates: {ood_detections} ({ood_detections/len(X):.2%})')
    
    # Save
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    
    results_to_save = {k: v for k, v in results.items()}
    # Remove scores lists for JSON brevity
    for key in ['isolation_forest', 'mahalanobis', 'elliptic_envelope']:
        if 'scores' in results_to_save[key]:
            results_to_save[key].pop('scores')
    
    with open(os.path.join(out_dir, 'zeroday_detection.json'), 'w') as f:
        json.dump({'zero_day_ood_detection': results_to_save}, f, indent=2)
    
    print('\n[OK] Zero-day report saved to reports/zeroday_detection.json')


if __name__ == '__main__':
    main()
