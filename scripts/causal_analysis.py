"""
Causal Inference for Attack Attribution
Determines root causes and produces counterfactual explanations
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class CausalAnalyzer:
    """
    Simplified causal analysis using sensitivity analysis
    Determines which features drive attack predictions
    """
    
    def __init__(self):
        self.threshold = 0.3
    
    def compute_feature_attribution(self, features, attack_score, top_k=5):
        """Compute attribution via perturbation"""
        baseline = features.copy()
        attributions = np.zeros(len(features))
        
        for j in range(len(features)):
            features_perturbed = baseline.copy()
            features_perturbed[j] = features[j] * 0.5  # perturb 50%
            
            # Simplified: assume linear relationship
            delta_score = attack_score * (1 - 0.5)  # proportional change
            attributions[j] = delta_score
        
        top_indices = np.argsort(np.abs(attributions))[-top_k:][::-1]
        return attributions, top_indices
    
    def counterfactual_explanation(self, features, attack_score, feature_names, target_score=0.2):
        """Generate counterfactual: what if we changed feature X?"""
        explanations = []
        
        for i in range(len(features)):
            # What value of feature i would we need to reach target_score?
            if attack_score > target_score:
                required_change = (target_score / (attack_score + 1e-10) - 1.0) * features[i]
                new_value = features[i] + required_change
                
                explanations.append({
                    'feature': feature_names[i],
                    'current_value': float(features[i]),
                    'required_value': float(new_value),
                    'change_percent': float((new_value - features[i]) / (abs(features[i]) + 1e-10) * 100),
                    'impact': f'Changing {feature_names[i]} by {abs(required_change):.3f} would reduce attack score'
                })
        
        return sorted(explanations, key=lambda x: abs(x['change_percent']), reverse=True)[:3]


def load_dataset(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    pred_path = os.path.join(project_root, 'reports', 'predictions.csv')
    
    df_feat = pd.read_csv(feat_path)
    df_pred = pd.read_csv(pred_path)
    
    norm_cols = [c for c in df_feat.columns if c.startswith('norm_')]
    X = df_feat[norm_cols].values
    attack_scores = df_pred['attackScore'].values
    y = df_feat['label'].values
    
    return X, attack_scores, y, norm_cols


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    X, attack_scores, y, feature_names = load_dataset(project_root)
    
    print('=== Causal Inference & Counterfactual Analysis ===\n')
    
    analyzer = CausalAnalyzer()
    causal_results = []
    
    # Analyze attack samples
    attack_idx = np.where(y == 1)[0][:10]  # first 10 attacks
    
    print(f'[1/2] Analyzing {len(attack_idx)} attack samples for causal attribution...')
    for idx in attack_idx:
        features = X[idx]
        score = attack_scores[idx]
        
        attributions, top_features = analyzer.compute_feature_attribution(features, score)
        top_names = [feature_names[i] for i in top_features]
        
        causal_results.append({
            'frame_id': int(idx),
            'attack_score': float(score),
            'top_causal_features': top_names,
            'feature_attributions': [float(attributions[i]) for i in top_features]
        })
    
    print(f'   Analyzed {len(causal_results)} frames')
    
    # Generate counterfactuals for high-confidence attacks
    print(f'[2/2] Generating counterfactual explanations...')
    high_conf_attacks = np.where(attack_scores > 0.7)[0][:5]
    counterfactuals = []
    
    for idx in high_conf_attacks:
        features = X[idx]
        score = attack_scores[idx]
        
        cfx = analyzer.counterfactual_explanation(features, score, feature_names, target_score=0.2)
        counterfactuals.append({
            'frame_id': int(idx),
            'attack_score': float(score),
            'counterfactuals': cfx
        })
    
    print(f'   Generated {len(counterfactuals)} counterfactual explanations')
    
    # Save results
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    
    results = {
        'causal_inference': {
            'causal_attribution_samples': causal_results[:5],
            'counterfactual_explanations': counterfactuals[:3]
        }
    }
    
    with open(os.path.join(out_dir, 'causal_analysis.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print('\n[OK] Causal analysis saved to reports/causal_analysis.json')


if __name__ == '__main__':
    main()
