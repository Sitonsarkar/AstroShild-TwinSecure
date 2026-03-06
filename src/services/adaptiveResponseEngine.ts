import type {
  AttackQueueEntry,
  AttackType,
  BaseSecurityAssessment,
  FormalVerificationResult,
  MitigationAction,
  MitigationStatus,
  RiskLevel,
  RuntimeAdaptiveResponse,
} from "../types/security.ts";

const POLICY_VERSION = "q-learning-v1";
const LEARNING_RATE = 0.24;
const DISCOUNT_FACTOR = 0.78;
const INITIAL_EXPLORATION = 0.12;

const ACTIONS: MitigationAction[] = [
  "monitor_only",
  "rate_limit_bus",
  "drop_suspicious_frames",
  "isolate_can_segment",
  "reset_gateway",
  "switch_redundant_channel",
];

const ACTION_LABELS: Record<MitigationAction, string> = {
  monitor_only: "Monitor Traffic",
  rate_limit_bus: "Rate Limit CAN Bus",
  drop_suspicious_frames: "Drop Suspicious Frames",
  isolate_can_segment: "Isolate CAN Segment",
  reset_gateway: "Reset Gateway ECU",
  switch_redundant_channel: "Switch To Redundant Channel",
};

const ACTION_COST: Record<MitigationAction, number> = {
  monitor_only: 0.02,
  rate_limit_bus: 0.08,
  drop_suspicious_frames: 0.11,
  isolate_can_segment: 0.19,
  reset_gateway: 0.22,
  switch_redundant_channel: 0.15,
};

const EFFECTIVENESS_MATRIX: Record<MitigationAction, Record<AttackType, number>> = {
  monitor_only: {
    normal: 0.92,
    dos: 0.12,
    spoofing: 0.1,
    fuzzing: 0.08,
    anomaly: 0.08,
  },
  rate_limit_bus: {
    normal: 0.45,
    dos: 0.72,
    spoofing: 0.34,
    fuzzing: 0.31,
    anomaly: 0.3,
  },
  drop_suspicious_frames: {
    normal: 0.42,
    dos: 0.66,
    spoofing: 0.58,
    fuzzing: 0.61,
    anomaly: 0.52,
  },
  isolate_can_segment: {
    normal: 0.35,
    dos: 0.79,
    spoofing: 0.68,
    fuzzing: 0.63,
    anomaly: 0.61,
  },
  reset_gateway: {
    normal: 0.31,
    dos: 0.72,
    spoofing: 0.64,
    fuzzing: 0.67,
    anomaly: 0.59,
  },
  switch_redundant_channel: {
    normal: 0.4,
    dos: 0.62,
    spoofing: 0.73,
    fuzzing: 0.65,
    anomaly: 0.57,
  },
};

type QRow = Record<MitigationAction, number>;

interface QueueState {
  activeCount: number;
  totalDetected: number;
  lastSeen: number;
}

interface AgentState {
  qTable: Map<string, QRow>;
  queue: Map<AttackType, QueueState>;
  iterations: number;
}

const AGENT_STATE: AgentState = {
  qTable: new Map<string, QRow>(),
  queue: new Map<AttackType, QueueState>(),
  iterations: 0,
};

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function riskLevelFromScore(score: number): RiskLevel {
  if (score < 0.3) return "low";
  if (score < 0.55) return "guarded";
  if (score < 0.78) return "high";
  return "critical";
}

function statusFromResidual(score: number, isAttack: boolean): MitigationStatus {
  if (!isAttack || score < 0.22) return "resolved";
  if (score < 0.48) return "stabilizing";
  if (score < 0.72) return "monitoring";
  return "escalated";
}

function buildStateKey(assessment: BaseSecurityAssessment, formal: FormalVerificationResult, queueLoadBucket: number) {
  return `${assessment.attackType}|${assessment.riskLevel}|${formal.verdict}|load:${queueLoadBucket}`;
}

function scoreStateKey(attackType: AttackType, riskLevel: RiskLevel, status: MitigationStatus, queueLoadBucket: number) {
  return `${attackType}|${riskLevel}|${status}|load:${queueLoadBucket}`;
}

function newRow(attackType: AttackType): QRow {
  const row = {} as QRow;
  for (const action of ACTIONS) {
    row[action] = EFFECTIVENESS_MATRIX[action][attackType] - ACTION_COST[action];
  }
  return row;
}

function getRow(key: string, attackType: AttackType): QRow {
  const found = AGENT_STATE.qTable.get(key);
  if (found) return found;
  const created = newRow(attackType);
  AGENT_STATE.qTable.set(key, created);
  return created;
}

function queueLoad() {
  let total = 0;
  for (const [attackType, queue] of AGENT_STATE.queue.entries()) {
    if (attackType === "normal") continue;
    total += queue.activeCount;
  }
  return total;
}

function queueLoadBucket(load: number) {
  if (load <= 1) return 0;
  if (load <= 3) return 1;
  return 2;
}

function chooseAction(row: QRow, assessment: BaseSecurityAssessment) {
  if (!assessment.isAttack) return "monitor_only" as MitigationAction;

  const explorationRate = AGENT_STATE.iterations < 120 ? INITIAL_EXPLORATION : 0.05;
  if (Math.random() < explorationRate) {
    const candidateActions = ACTIONS.filter((action) => action !== "monitor_only");
    return candidateActions[Math.floor(Math.random() * candidateActions.length)];
  }

  let bestAction = ACTIONS[0];
  for (const action of ACTIONS) {
    if (row[action] > row[bestAction]) {
      bestAction = action;
    }
  }
  return bestAction;
}

function updateQueue(assessment: BaseSecurityAssessment) {
  const now = Date.now();

  for (const [attackType, entry] of AGENT_STATE.queue.entries()) {
    const decayed = Math.max(0, Math.floor(entry.activeCount * 0.86));
    AGENT_STATE.queue.set(attackType, {
      ...entry,
      activeCount: decayed,
    });
  }

  if (assessment.isAttack && assessment.attackType !== "normal") {
    const existing = AGENT_STATE.queue.get(assessment.attackType) ?? {
      activeCount: 0,
      totalDetected: 0,
      lastSeen: now,
    };

    AGENT_STATE.queue.set(assessment.attackType, {
      activeCount: Math.min(10, existing.activeCount + 2),
      totalDetected: existing.totalDetected + 1,
      lastSeen: now,
    });
  }
}

function queueAsList(): AttackQueueEntry[] {
  const items: AttackQueueEntry[] = [];
  for (const [attackType, entry] of AGENT_STATE.queue.entries()) {
    if (attackType === "normal") continue;
    items.push({
      attackType,
      activeCount: entry.activeCount,
      totalDetected: entry.totalDetected,
      lastSeen: entry.lastSeen,
    });
  }
  return items.sort((left, right) => right.activeCount - left.activeCount);
}

function mitigationEffect(
  action: MitigationAction,
  assessment: BaseSecurityAssessment,
  formal: FormalVerificationResult,
  totalQueueLoad: number,
) {
  const base = EFFECTIVENESS_MATRIX[action][assessment.attackType];
  const verificationPenalty = formal.verdict === "violated" ? 0.05 : formal.verdict === "warning" ? 0.02 : -0.03;
  const highRiskBoost =
    assessment.riskLevel === "critical"
      ? action === "isolate_can_segment" || action === "reset_gateway"
        ? 0.11
        : -0.03
      : 0;
  const queuePenalty = totalQueueLoad > 3 && action === "monitor_only" ? 0.16 : 0;
  const stochastic = (Math.random() - 0.5) * 0.04;

  return clamp(base - verificationPenalty + highRiskBoost - queuePenalty + stochastic, 0.05, 0.97);
}

function buildRationale(action: MitigationAction, assessment: BaseSecurityAssessment, formal: FormalVerificationResult) {
  if (!assessment.isAttack) {
    return "Traffic is benign; policy keeps monitor-only mode with low operational overhead.";
  }
  if (action === "isolate_can_segment") {
    return `High-risk ${assessment.attackType} pattern detected. Segment isolation chosen to contain spread after ${formal.verdict} formal verdict.`;
  }
  if (action === "rate_limit_bus") {
    return `Burst-like traffic indicates ${assessment.attackType}; rate limiting reduces CAN flood intensity while maintaining availability.`;
  }
  if (action === "drop_suspicious_frames") {
    return `Frame-level filtering selected to suppress malicious packets linked to ${assessment.attackType}.`;
  }
  if (action === "reset_gateway") {
    return `Gateway reset selected to clear compromised control path and reinitialize trusted state.`;
  }
  if (action === "switch_redundant_channel") {
    return `Redundant communication channel activated to bypass suspected compromised path.`;
  }
  return "Policy continues monitoring while collecting additional evidence.";
}

export function applyRuntimeAdaptiveResponse(
  assessment: BaseSecurityAssessment,
  formalVerification: FormalVerificationResult,
): RuntimeAdaptiveResponse {
  AGENT_STATE.iterations += 1;
  updateQueue(assessment);

  const currentLoad = queueLoad();
  const loadBucket = queueLoadBucket(currentLoad);
  const stateKey = buildStateKey(assessment, formalVerification, loadBucket);
  const row = getRow(stateKey, assessment.attackType);
  const action = chooseAction(row, assessment);

  const effectiveness = mitigationEffect(action, assessment, formalVerification, currentLoad);
  const residualRisk = clamp(assessment.riskScore * (1 - effectiveness), 0, 1);
  const residualRiskLevel = riskLevelFromScore(residualRisk);
  const status = statusFromResidual(residualRisk, assessment.isAttack);

  const rewardBase = assessment.riskScore - residualRisk;
  const statusBonus = status === "resolved" ? 0.5 : status === "stabilizing" ? 0.2 : status === "escalated" ? -0.4 : 0;
  const reward = Number((rewardBase * 1.8 + statusBonus - ACTION_COST[action]).toFixed(4));

  const nextStateKey = scoreStateKey(assessment.attackType, residualRiskLevel, status, loadBucket);
  const nextRow = getRow(nextStateKey, assessment.attackType);
  const nextBest = Math.max(...ACTIONS.map((candidate) => nextRow[candidate]));
  row[action] += LEARNING_RATE * (reward + DISCOUNT_FACTOR * nextBest - row[action]);

  return {
    mode: "runtime-adaptive",
    policyVersion: POLICY_VERSION,
    selectedAction: action,
    actionLabel: ACTION_LABELS[action],
    rationale: buildRationale(action, assessment, formalVerification),
    reward,
    qValue: Number(row[action].toFixed(4)),
    effectiveness: Number(effectiveness.toFixed(3)),
    residualRiskScore: Number(residualRisk.toFixed(3)),
    residualRiskLevel,
    status,
    attackQueue: queueAsList(),
  };
}
