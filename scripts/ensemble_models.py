"""
Ensemble ML Models: Random Forest, XGBoost, LSTM for vehicle intrusion detection
Combines multiple algorithms for robust attack classification
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve, auc, precision_recall_fscore_support, confusion_matrix
try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from tensorflow import keras
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential
except ImportError:
    keras = None
    LSTM = Dense = Dropout = Sequential = None


def load_dataset(project_root):
    feat_path = os.path.join(project_root, 'reports', 'features.csv')
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f'features.csv not found in {feat_path}')
    df = pd.read_csv(feat_path)
    return df


def prepare_data(df):
    norm_cols = [c for c in df.columns if c.startswith('norm_')]
    X = df[norm_cols].values
    y = (df['label'].values).astype(int)
    return X, y, norm_cols


def train_random_forest(X_train, X_test, y_train, y_test):
    print('[1/3] Training Random Forest...')
    rf = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5,
                                random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]
    
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)
    
    results = {
        'model': 'random_forest',
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'auc': float(auc_score),
        'feature_importance': dict(zip(range(len(rf.feature_importances_)), 
                                       rf.feature_importances_.tolist()))
    }
    return rf, results, y_prob


def train_xgboost(X_train, X_test, y_train, y_test):
    if XGBClassifier is None:
        print('[2/3] XGBoost not available, skipping...')
        return None, None, None
    
    print('[2/3] Training XGBoost...')
    xgb = XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8, random_state=42, 
                        use_label_encoder=False, eval_metric='logloss')
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    y_prob = xgb.predict_proba(X_test)[:, 1]
    
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = auc(fpr, tpr)
    
    results = {
        'model': 'xgboost',
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'auc': float(auc_score),
        'feature_importance': dict(zip(range(len(xgb.feature_importances_)), 
                                       xgb.feature_importances_.tolist()))
    }
    return xgb, results, y_prob


def train_lstm(X_train, X_test, y_train, y_test):
    if Sequential is None:
        print('[3/3] TensorFlow not available, skipping LSTM...')
        return None, None, None

    print('[3/3] Training LSTM for temporal sequences...')
    # Reshape for LSTM (samples, timesteps, features)
    # Use sliding window approach
    window = 5
    if len(X_train) <= window or len(X_test) <= window:
        print('[3/3] Not enough samples for LSTM window, skipping...')
        return None, None, None
    X_train_seq = np.array([X_train[i:i+window] for i in range(len(X_train)-window)])
    y_train_seq = y_train[window:]
    
    X_test_seq = np.array([X_test[i:i+window] for i in range(len(X_test)-window)])
    y_test_seq = y_test[window:]
    
    model = Sequential([
        LSTM(64, activation='relu', input_shape=(window, X_train.shape[1])),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(X_train_seq, y_train_seq, epochs=50, batch_size=32, verbose=0)
    
    y_prob = model.predict(X_test_seq, verbose=0).flatten()
    y_pred = (y_prob > 0.5).astype(int)
    
    prec, rec, f1, _ = precision_recall_fscore_support(y_test_seq, y_pred, average='binary')
    fpr, tpr, _ = roc_curve(y_test_seq, y_prob)
    auc_score = auc(fpr, tpr)
    
    results = {
        'model': 'lstm',
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'auc': float(auc_score),
        'temporal_window': window
    }
    return model, results, y_prob




def ensemble_voting(y_prob_rf, y_prob_xgb, y_prob_lstm, y_test):
    """Combine predictions using soft voting across available models."""
    probs = []
    if y_prob_rf is not None:
        probs.append(np.asarray(y_prob_rf))
    if y_prob_xgb is not None:
        probs.append(np.asarray(y_prob_xgb))
    if y_prob_lstm is not None:
        probs.append(np.asarray(y_prob_lstm))

    if not probs:
        raise ValueError("No model probabilities provided to ensemble_voting")

    # Align lengths so broadcasting works even when LSTM outputs fewer rows
    min_len = min(len(p) for p in probs)
    probs = [p[:min_len] for p in probs]
    y_test_aligned = y_test[:min_len]

    ensemble_prob = np.mean(probs, axis=0)
    ensemble_pred = (ensemble_prob > 0.5).astype(int)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test_aligned, ensemble_pred, average='binary', zero_division=0
    )
    fpr, tpr, _ = roc_curve(y_test_aligned, ensemble_prob)
    auc_score = auc(fpr, tpr)

    return {
        'model': 'ensemble_voting',
        'precision': float(prec),
        'recall': float(rec),
        'f1': float(f1),
        'auc': float(auc_score),
        'num_models': len(probs)
    }, ensemble_prob


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    df = load_dataset(project_root)
    X, y, norm_cols = prepare_data(df)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Train all models
    rf, rf_results, y_prob_rf = train_random_forest(X_train, X_test, y_train, y_test)
    xgb, xgb_results, y_prob_xgb = train_xgboost(X_train, X_test, y_train, y_test)
    lstm, lstm_results, y_prob_lstm = train_lstm(X_train, X_test, y_train, y_test)
    tf_model = tf_results = y_prob_tf = None
    tcn_model = tcn_results = y_prob_tcn = None

    # Ensemble voting
    ensemble_results, ensemble_prob = ensemble_voting(y_prob_rf, y_prob_xgb, y_prob_lstm, y_test)

    # Save results
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)

    all_results = {
        'random_forest': rf_results,
        'xgboost': xgb_results if xgb_results else None,
        'lstm': lstm_results,
        'transformer': tf_results,
        'tcn': tcn_results,
        'ensemble': ensemble_results
    }
    
    with open(os.path.join(out_dir, 'ensemble_results.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print('\n=== ENSEMBLE MODEL RESULTS ===')
    for model_name, results in all_results.items():
        if results is None:
            continue
        print(f'\n{model_name.upper()}:')
        print(f'  Precision: {results["precision"]:.4f}')
        print(f'  Recall:    {results["recall"]:.4f}')
        print(f'  F1-Score:  {results["f1"]:.4f}')
        print(f'  AUC-ROC:   {results["auc"]:.4f}')
    
    print(f'\nResults saved to {os.path.join(out_dir, "ensemble_results.json")}')


if __name__ == '__main__':
    main()
