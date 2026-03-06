"""
Multi-Stage Attack Detection: HMM-based attack sequence detection
Detects reconnaissance → exploitation → persistence attack chains
"""
import os
import json
import numpy as np
import pandas as pd

try:
    from hmmlearn import hmm
except ImportError:
    hmm = None


def load_dataset(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    pred_path = os.path.join(project_root, 'reports', 'predictions.csv')
    df_feat = pd.read_csv(feat_path)
    df_pred = pd.read_csv(pred_path)
    
    norm_cols = [c for c in df_feat.columns if c.startswith('norm_')]
    X = df_feat[norm_cols].values
    y = df_feat['label'].values
    attack_type = df_pred['attackType'].values
    
    return X, y, attack_type, norm_cols


def discretize_features(X, n_bins=3):
    """Quantize features to discrete states (0, 1, 2 = low, medium, high)"""
    X_discrete = np.zeros_like(X, dtype=int)
    for col in range(X.shape[1]):
        X_discrete[:, col] = np.digitize(X[:, col], np.percentile(X[:, col], [33, 67])) - 1
    return X_discrete


def train_hmm_models(X_discrete, y, attack_type):
    """Train HMM for normal and attack sequences"""
    # Normal behavior HMM (should be low entropy, repetitive)
    normal_idx = y == 0
    X_normal = X_discrete[normal_idx]
    
    # Attack sequences (should have high entropy, sudden changes)
    attack_idx = y == 1
    X_attack = X_discrete[attack_idx]
    
    print('[1/2] Training Normal Behavior HMM...')
    hmm_normal = hmm.GaussianHMM(n_components=2, covariance_type='diag', random_state=42)
    try:
        hmm_normal.fit(X_normal.astype(float))
        normal_loglik = hmm_normal.score(X_normal.astype(float))
    except:
        normal_loglik = -np.inf
    
    print('[2/2] Training Attack Pattern HMM...')
    hmm_attack = hmm.GaussianHMM(n_components=3, covariance_type='diag', random_state=42)
    try:
        hmm_attack.fit(X_attack.astype(float))
        attack_loglik = hmm_attack.score(X_attack.astype(float))
    except:
        attack_loglik = -np.inf
    
    return hmm_normal, hmm_attack, normal_loglik, attack_loglik


def detect_attack_sequences(X, hmm_normal, hmm_attack, window_size=5):
    """
    Detect multi-frame attack sequences by sliding window.
    Returns likelihood ratio and attack stage.
    """
    detections = []
    
    for i in range(len(X) - window_size):
        window = X[i:i+window_size].astype(float)
        
        try:
            normal_score = hmm_normal.score(window)
        except:
            normal_score = -np.inf
        
        try:
            attack_score = hmm_attack.score(window)
        except:
            attack_score = -np.inf
        
        # Likelihood ratio
        likelihood_ratio = attack_score - normal_score
        is_attack = likelihood_ratio > 0
        
        # Stage estimation (simplified: entropy-based)
        entropy = -np.sum(np.mean(window, axis=0) * np.log(np.mean(window, axis=0) + 1e-10))
        if entropy < 0.5:
            stage = 'reconnaissance'
        elif entropy < 1.0:
            stage = 'exploitation'
        else:
            stage = 'persistence'
        
        detections.append({
            'frame_start': i,
            'frame_end': i + window_size,
            'likelihood_ratio': float(likelihood_ratio),
            'is_attack': bool(is_attack),
            'stage': stage,
            'confidence': float(1.0 / (1.0 + np.exp(-likelihood_ratio)))
        })
    
    return detections


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    X, y, attack_type, _ = load_dataset(project_root)

    if hmm is None:
        print('hmmlearn not available, skipping multi-stage attack detection.')
        out_dir = os.path.join(project_root, 'reports')
        os.makedirs(out_dir, exist_ok=True)
        placeholder = {
            'multi_stage_attack_detection': {
                'skipped': True,
                'reason': 'hmmlearn not installed'
            }
        }
        with open(os.path.join(out_dir, 'multi_stage_attacks.json'), 'w') as f:
            json.dump(placeholder, f, indent=2)
        return
    
    print('=== Multi-Stage Attack Sequence Detection ===\n')
    
    # Discretize
    X_discrete = discretize_features(X, n_bins=3)
    
    # Train HMMs
    hmm_normal, hmm_attack, normal_ll, attack_ll = train_hmm_models(X_discrete, y, attack_type)
    
    # Detect sequences
    detections = detect_attack_sequences(X, hmm_normal, hmm_attack, window_size=5)
    
    # Analyze attack stages
    stages = {}
    for det in detections:
        if det['is_attack']:
            stage = det['stage']
            if stage not in stages:
                stages[stage] = []
            stages[stage].append(det)
    
    print(f'\nDetected sequences: {len([d for d in detections if d["is_attack"]])} / {len(detections)}')
    print('\nAttack Stages Found:')
    for stage, dets in stages.items():
        print(f'  {stage}: {len(dets)} detections (avg conf: {np.mean([d["confidence"] for d in dets]):.3f})')
    
    # Save
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    
    results = {
        'multi_stage_attack_detection': {
            'total_windows': len(detections),
            'attack_windows': len([d for d in detections if d['is_attack']]),
            'stages_detected': list(stages.keys()),
            'num_sequences': len(stages),
            'sample_sequences': [detections[j:j+10] for j in range(0, min(3, len(detections)), 10)]
        }
    }
    
    with open(os.path.join(out_dir, 'multi_stage_attacks.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print('\n[OK] Multi-stage attack report saved to reports/multi_stage_attacks.json')


if __name__ == '__main__':
    main()
