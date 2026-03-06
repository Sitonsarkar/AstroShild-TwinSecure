export type TrafficScenario = "normal" | "dos" | "spoofing" | "fuzzing";

export type AttackType = "normal" | "dos" | "spoofing" | "fuzzing" | "anomaly";

export type RiskLevel = "low" | "guarded" | "high" | "critical";

export type MitigationStatus = "monitoring" | "resolved" | "stabilizing" | "escalated";

export type MitigationAction =
  | "monitor_only"
  | "rate_limit_bus"
  | "drop_suspicious_frames"
  | "isolate_can_segment"
  | "reset_gateway"
  | "switch_redundant_channel";

export interface CANData {
  id_mf: number;
  dlc: number;
  payload: number[];
  td_ts_mf: number;
  td_id_mf: number;
}

export interface VehicleSensors {
  speed: number;
  coolantTemp: number;
  engineRpm: number;
  throttlePosition: number;
  brakePressure: number;
  steeringAngle: number;
  batteryVoltage: number;
  fuelLevel: number;
  yawRate: number;
  intakeAirTemp: number;
}

export interface TelemetryFrame {
  timestamp: number;
  speed: number;
  coolantTemp: number;
  sensors: VehicleSensors;
  indicatorStatus: "active" | "inactive";
  scenario: TrafficScenario;
  simulatedAttack: boolean;
  canBus: CANData;
}

export interface SyntheticCanSample extends CANData {
  sensors: VehicleSensors;
  scenario: TrafficScenario;
  label: 0 | 1;
}

export interface ShapValue {
  feature: string;
  value: number;
  rawValue: number;
  baseline: number;
  direction: "up" | "down";
}

export interface DatasetStats {
  sampleCount: number;
  attackRatio: number;
  validationAccuracy: number;
  deepLearningEpochs: number;
}

export interface ModelCheckingProperty {
  id: string;
  formula: string;
  description: string;
  value: number;
  comparator: ">=" | "<=";
  threshold: number;
  satisfied: boolean;
}

export interface LikelyPath {
  states: string[];
  probability: number;
}

export interface FormalVerificationResult {
  engine: string;
  verdict: "verified" | "warning" | "violated";
  states: string[];
  transitionMatrix: number[][];
  initialDistribution: number[];
  properties: ModelCheckingProperty[];
  likelyAttackPath: LikelyPath;
}

export interface AttackQueueEntry {
  attackType: AttackType;
  activeCount: number;
  totalDetected: number;
  lastSeen: number;
}

export interface RuntimeAdaptiveResponse {
  mode: "runtime-adaptive";
  policyVersion: string;
  selectedAction: MitigationAction;
  actionLabel: string;
  rationale: string;
  reward: number;
  qValue: number;
  effectiveness: number;
  residualRiskScore: number;
  residualRiskLevel: RiskLevel;
  status: MitigationStatus;
  attackQueue: AttackQueueEntry[];
}

export interface BaseSecurityAssessment {
  isAttack: boolean;
  confidence: number;
  riskScore: number;
  riskLevel: RiskLevel;
  attackType: AttackType;
  explanation: string;
  shapValues: ShapValue[];
  ruleHits: string[];
  detector: string;
  modelVersion: string;
  datasetStats: DatasetStats;
}

export interface SecurityAssessment extends BaseSecurityAssessment {
  postMitigationRiskScore: number;
  postMitigationRiskLevel: RiskLevel;
  mitigationStatus: MitigationStatus;
  runtimeAdaptiveResponse: RuntimeAdaptiveResponse;
  formalVerification: FormalVerificationResult;
  postMitigationVerification: FormalVerificationResult;
}
