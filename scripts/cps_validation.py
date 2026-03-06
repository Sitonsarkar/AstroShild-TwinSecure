"""
CPS Model Validation: Physics-based checks for vehicle dynamics
Detects control law violations and physically impossible states
"""
import os
import json
import numpy as np
import pandas as pd


class VehicleDynamicsValidator:
    """Validate CAN signals against physics constraints"""
    
    def __init__(self):
        # Physical constants (example vehicle)
        self.max_acceleration = 10.0  # m/s^2
        self.max_deceleration = 15.0  # m/s^2
        self.max_speed = 200  # km/h
        self.max_steering_rate = 45  # deg/s
        self.engine_inertia_time = 0.5  # seconds to reach RPM change
    
    def check_acceleration_consistency(self, speed_prev, speed_curr, time_delta=0.1):
        """Check if speed change is physically possible"""
        if time_delta <= 0:
            return None
        
        accel = (speed_curr - speed_prev) / time_delta
        
        if abs(accel) > self.max_acceleration:
            return {
                'violation': 'acceleration_too_high',
                'actual': float(accel),
                'max_allowed': float(self.max_acceleration),
                'severity': 'critical'
            }
        return None
    
    def check_throttle_brake_logic(self, throttle, brake):
        """Check for simultaneous throttle and brake (logical inconsistency)"""
        if throttle > 50 and brake > 30:
            return {
                'violation': 'throttle_brake_conflict',
                'throttle': float(throttle),
                'brake': float(brake),
                'severity': 'high'
            }
        return None
    
    def check_rpm_speed_consistency(self, rpm, speed, gear=1):
        """Check RPM-speed relationship for gear"""
        # Simplified: RPM should roughly match speed * gear_ratio
        gear_ratios = {1: 0.1, 2: 0.15, 3: 0.2}
        gear_ratio = gear_ratios.get(gear, 0.1)
        
        expected_rpm_min = speed * gear_ratio * 0.8
        expected_rpm_max = speed * gear_ratio * 1.2
        
        if not (expected_rpm_min <= rpm <= expected_rpm_max):
            return {
                'violation': 'rpm_speed_mismatch',
                'rpm': float(rpm),
                'speed': float(speed),
                'expected_rpm_range': [float(expected_rpm_min), float(expected_rpm_max)],
                'severity': 'medium'
            }
        return None
    
    def check_voltage_stability(self, voltage, nominal=13.8):
        """Check battery voltage for abnormal variations"""
        min_vol = nominal * 0.85
        max_vol = nominal * 1.15
        
        if not (min_vol <= voltage <= max_vol):
            return {
                'violation': 'voltage_out_of_range',
                'voltage': float(voltage),
                'nominal': float(nominal),
                'acceptable_range': [float(min_vol), float(max_vol)],
                'severity': 'medium'
            }
        return None
    
    def check_steering_rate(self, steering_prev, steering_curr, time_delta=0.1):
        """Check steering rate of change"""
        if time_delta <= 0:
            return None
        
        steering_rate = abs(steering_curr - steering_prev) / time_delta
        
        if steering_rate > self.max_steering_rate:
            return {
                'violation': 'steering_rate_too_fast',
                'rate': float(steering_rate),
                'max_allowed': float(self.max_steering_rate),
                'severity': 'high'
            }
        return None
    
    def check_thermal_stress(self, coolant_temp, intake_temp):
        """Check for overheating or extreme conditions"""
        if coolant_temp > 130:
            return {
                'violation': 'engine_overheat',
                'coolant_temp': float(coolant_temp),
                'threshold': 130.0,
                'severity': 'critical'
            }
        if intake_temp > 70:
            return {
                'violation': 'intake_temp_extreme',
                'intake_temp': float(intake_temp),
                'threshold': 70.0,
                'severity': 'medium'
            }
        return None


def load_dataset(project_root):
    data_path = os.path.join(project_root, 'dataset.csv')
    if not os.path.exists(data_path):
        return None
    return pd.read_csv(data_path)


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    df = load_dataset(project_root)
    
    if df is None:
        print('ERROR: dataset.csv not found')
        return
    
    print('=== CPS Model Validation (Physics-Based Checks) ===\n')
    
    validator = VehicleDynamicsValidator()
    violations = {
        'acceleration': [], 'throttle_brake': [], 'rpm_speed': [],
        'voltage': [], 'steering': [], 'thermal': []
    }
    
    print('[1/6] Checking acceleration consistency...')
    for i in range(1, len(df)):
        speed_prev = df['speed'].iloc[i-1]
        speed_curr = df['speed'].iloc[i]
        v = validator.check_acceleration_consistency(speed_prev, speed_curr)
        if v:
            violations['acceleration'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["acceleration"])}')
    
    print('[2/6] Checking throttle-brake conflicts...')
    for i in range(len(df)):
        throttle = df['throttlePosition'].iloc[i]
        brake = df['brakePressure'].iloc[i]
        v = validator.check_throttle_brake_logic(throttle, brake)
        if v:
            violations['throttle_brake'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["throttle_brake"])}')
    
    print('[3/6] Checking RPM-speed consistency...')
    for i in range(len(df)):
        rpm = df['engineRpm'].iloc[i]
        speed = df['speed'].iloc[i]
        v = validator.check_rpm_speed_consistency(rpm, speed, gear=1)
        if v:
            violations['rpm_speed'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["rpm_speed"])}')
    
    print('[4/6] Checking voltage stability...')
    for i in range(len(df)):
        voltage = df['batteryVoltage'].iloc[i]
        v = validator.check_voltage_stability(voltage)
        if v:
            violations['voltage'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["voltage"])}')
    
    print('[5/6] Checking steering rate...')
    for i in range(1, len(df)):
        steering_prev = df['steeringAngle'].iloc[i-1]
        steering_curr = df['steeringAngle'].iloc[i]
        v = validator.check_steering_rate(steering_prev, steering_curr)
        if v:
            violations['steering'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["steering"])}')
    
    print('[6/6] Checking thermal stress...')
    for i in range(len(df)):
        coolant = df['coolantTemp'].iloc[i]
        intake = df['intakeAirTemp'].iloc[i]
        v = validator.check_thermal_stress(coolant, intake)
        if v:
            violations['thermal'].append({'frame': i, **v})
    print(f'   Violations: {len(violations["thermal"])}')
    
    # Summary
    total_violations = sum(len(v) for v in violations.values())
    print(f'\n=== SUMMARY ===')
    print(f'Total physics violations: {total_violations}')
    for key, vals in violations.items():
        if vals:
            print(f'  {key}: {len(vals)}')
    
    # Save
    out_dir = os.path.join(project_root, 'reports')
    os.makedirs(out_dir, exist_ok=True)
    
    results = {
        'cps_model_validation': {
            'total_frames': len(df),
            'total_violations': total_violations,
            'violation_categories': {k: len(v) for k, v in violations.items()},
            'violation_rate': float(total_violations / len(df))
        }
    }
    
    with open(os.path.join(out_dir, 'cps_validation.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print('\n[OK] CPS validation report saved to reports/cps_validation.json')


if __name__ == '__main__':
    main()
