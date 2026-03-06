import pandas as pd
import numpy as np
import shap
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

"""
AstraShield TwinSecure: Sensor-Fusion Security Model
Approach: "AURORA-GUARDIAN: adaptive digital twin security for cyber-physical vehicles"

Requirements:
pip install pandas numpy shap scikit-learn
"""

def generate_synthetic_can_data(n_samples=1000):
    """
    Generates synthetic CAN bus traffic data.
    Features based on the paper: TS, CAN_PL_0-7, ID_MF, TD_TS_MF, TD_ID_MF, DLC
    """
    np.random.seed(42)
    
    # Normal Traffic
    normal_data = {
        'ID_MF': np.random.randint(0, 2047, n_samples),
        'DLC': np.full(n_samples, 8),
        'TD_TS_MF': np.random.uniform(0.001, 0.01, n_samples),
        'TD_ID_MF': np.random.uniform(0.001, 0.05, n_samples),
        'CAN_PL_0': np.random.randint(0, 256, n_samples),
        'CAN_PL_1': np.random.randint(0, 256, n_samples),
        'label': 0 # Normal
    }
    
    # Attack Traffic
    attack_samples = n_samples // 4
    attack_data = {
        'ID_MF': np.random.choice([0, 2047, 123], attack_samples),
        'DLC': np.random.choice([8, 0], attack_samples),
        'TD_TS_MF': np.random.uniform(0.0001, 0.0005, attack_samples),
        'TD_ID_MF': np.random.uniform(0, 0.001, attack_samples),
        'CAN_PL_0': np.random.randint(0, 256, attack_samples),
        'CAN_PL_1': np.random.randint(0, 256, attack_samples),
        'label': 1 # Attack
    }
    
    df_normal = pd.DataFrame(normal_data)
    df_attack = pd.DataFrame(attack_data)
    
    return pd.concat([df_normal, df_attack]).sample(frac=1).reset_index(drop=True)

def run_aurora_guardian_simulation():
    print("--- AURORA-GUARDIAN: Sensor-Fusion Security Simulation ---")
    
    # 1. Data Collection
    print("[1/4] Generating synthetic CAN bus dataset...")
    data = generate_synthetic_can_data()
    X = data.drop('label', axis=1)
    y = data['label']
    
    # 2. Preprocessing
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    # 3. Model Building (DNN/MLP)
    print("[2/4] Training Deep Neural Network (MLPClassifier)...")
    model = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=500, random_state=42)
    model.fit(X_train, y_train)
    
    # 4. Evaluation
    predictions = model.predict(X_test)
    print("\nModel Performance:")
    print(classification_report(y_test, predictions, target_names=['Normal', 'Attack']))
    
    # 5. XAI: SHAP Explanations
    print("\n[3/4] Generating XAI Explanations using SHAP...")
    explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 50))
    
    # Pick an attack sample to explain
    attack_indices = np.where(y_test == 1)[0]
    sample_idx = attack_indices[0]
    sample_data = X_test[sample_idx].reshape(1, -1)
    
    shap_values = explainer.shap_values(sample_data)
    
    print(f"\n[4/4] Explanation for Sample #{sample_idx} (Predicted: {'Attack' if predictions[sample_idx] == 1 else 'Normal'})")
    
    feature_names = X.columns
    importance = pd.DataFrame({
        'Feature': feature_names,
        'SHAP Value': shap_values[0]
    }).sort_values(by='SHAP Value', ascending=False)
    
    print(importance)

if __name__ == "__main__":
    run_aurora_guardian_simulation()
