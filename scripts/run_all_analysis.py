"""
Master Runner: Execute all advanced ML/AI modules in sequence
Generates comprehensive research report with all analysis
"""
import os
import sys
import subprocess
import json
from datetime import datetime


def run_script(script_path, description):
    """Run a Python script and capture output"""
    print(f'\n{"="*60}')
    print(f'>>> {description}')
    print(f'{"="*60}')
    
    try:
        result = subprocess.run([sys.executable, script_path],
                              capture_output=False, text=True)
        if result.returncode == 0:
            print(f'[OK] {description} completed successfully')
            return True
        else:
            print(f'[FAIL] {description} failed')
            return False
    except Exception as e:
        print(f'[FAIL] Error running {description}: {e}')
        return False


def collect_reports(project_root):
    """Collect all generated reports"""
    reports_dir = os.path.join(project_root, 'reports')
    
    summary = {
        'generated_at': datetime.now().isoformat(),
        'reports': {}
    }
    
    report_files = [
        'evaluation.json',
        'ensemble_results.json',
        'adversarial_robustness.json',
        'multi_stage_attacks.json',
        'zeroday_detection.json',
        'cps_validation.json',
        'causal_analysis.json',
        'per_attack_metrics.json',
        'baseline_comparison.json',
        'calibration.json',
        'robustness_noise_shift.json'
    ]
    
    for report in report_files:
        report_path = os.path.join(reports_dir, report)
        if os.path.exists(report_path):
            try:
                with open(report_path, 'r') as f:
                    summary['reports'][report] = json.load(f)
            except:
                summary['reports'][report] = 'Error reading report'
    
    return summary


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    scripts_dir = os.path.join(project_root, 'scripts')
    reports_dir = os.path.join(project_root, 'reports')
    
    print(f'\n{"#"*60}')
    print(f'# ADVANCED ML/AI INTRUSION DETECTION ANALYSIS')
    print(f'# Project: AURORA-GUARDIAN Vehicle Digital Twin Security')
    print(f'# Path: {project_root}')
    print(f'{"#"*60}')
    
    results_log = []
    
    # Step 1: Ensemble ML
    print(f'\n[STEP 1/6] Ensemble ML Models')
    if run_script(os.path.join(scripts_dir, 'ensemble_models.py'), 
                  'Ensemble (RF + XGBoost + LSTM)'):
        results_log.append('[OK] Ensemble models trained')
    
    # Step 2: Adversarial Robustness
    print(f'\n[STEP 2/6] Adversarial Robustness')
    if run_script(os.path.join(scripts_dir, 'adversarial_robustness.py'), 
                  'FGSM/PGD adversarial testing'):
        results_log.append('[OK] Adversarial robustness tested')
    
    # Step 3: Multi-Stage Attacks
    print(f'\n[STEP 3/6] Multi-Stage Attack Detection')
    if run_script(os.path.join(scripts_dir, 'multi_stage_attacks.py'), 
                  'HMM-based sequence detection'):
        results_log.append('[OK] Multi-stage attacks detected')
    
    # Step 4: Zero-Day Detection
    print(f'\n[STEP 4/6] Zero-Day Anomaly Detection')
    if run_script(os.path.join(scripts_dir, 'zeroday_detection.py'), 
                  'OOD detection (Isolation Forest + Mahalanobis)'):
        results_log.append('[OK] Zero-day detection enabled')
    
    # Step 5: CPS Validation
    print(f'\n[STEP 5/6] CPS Model Validation')
    if run_script(os.path.join(scripts_dir, 'cps_validation.py'), 
                  'Physics-based constraint checking'):
        results_log.append('[OK] CPS validation complete')
    
    # Step 6: Causal Analysis
    print(f'\n[STEP 6/6] Causal Inference')
    if run_script(os.path.join(scripts_dir, 'causal_analysis.py'), 
                  'Counterfactual analysis'):
        results_log.append('[OK] Causal analysis complete')

    # Optional: Calibration analysis (does not affect pipeline if missing)
    print(f'\n[STEP 7/8] Calibration Analysis')
    if run_script(os.path.join(scripts_dir, 'calibration_analysis.py'),
                  'Reliability & calibration metrics'):
        results_log.append('[OK] Calibration analysis complete')

    # Optional: Robustness under noise/dropout/jitter
    print(f'\n[STEP 8/8] Robustness under noise/dropout')
    if run_script(os.path.join(scripts_dir, 'robustness_noise_shift.py'),
                  'Sensor noise/dropout/timing jitter'):
        results_log.append('[OK] Robustness noise/jitter complete')
    
    # Collect all reports
    print(f'\n{"="*60}')
    print('Collecting all reports...')
    print(f'{"="*60}')
    
    summary = collect_reports(project_root)
    
    # Write master report
    master_report_path = os.path.join(reports_dir, 'MASTER_REPORT.json')
    with open(master_report_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    # Print summary
    print(f'\n{"#"*60}')
    print(f'# ANALYSIS COMPLETE')
    print(f'{"#"*60}')
    print(f'\nExecution Log:')
    for log in results_log:
        print(f'  {log}')
    
    print(f'\nGenerated Reports:')
    for report in summary['reports'].keys():
        print(f'  - {report}')
    
    print(f'\nMaster Report: {master_report_path}')
    print(f'\nAll reports in: {reports_dir}/')
    
    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
