import type { BaseSecurityAssessment, FormalVerificationResult, ModelCheckingProperty } from "../types/security.ts";

const STATES = ["Secure", "Suspicious", "Attack", "Mitigation"] as const;
const SECURE = 0;
const SUSPICIOUS = 1;
const ATTACK = 2;
const MITIGATION = 3;

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function normalizeRow(values: number[]) {
  const total = values.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return [1, 0, 0, 0];
  return values.map((value) => value / total);
}

function buildTransitionMatrix(riskScore: number, isAttack: boolean) {
  const secureToAttack = clamp(0.02 + riskScore * 0.3 + (isAttack ? 0.05 : 0), 0.02, 0.45);
  const secureToSuspicious = clamp(0.08 + riskScore * 0.36, 0.08, 0.55);
  const secureToMitigation = clamp(0.03 + (1 - riskScore) * 0.08, 0.03, 0.18);
  const secureToSecure = Math.max(0.02, 1 - secureToAttack - secureToSuspicious - secureToMitigation);

  const suspiciousToAttack = clamp(0.14 + riskScore * 0.58, 0.14, 0.9);
  const suspiciousToMitigation = clamp(0.12 + (1 - riskScore) * 0.2, 0.12, 0.4);
  const suspiciousToSecure = clamp(0.05 + (1 - riskScore) * 0.25, 0.05, 0.45);
  const suspiciousToSuspicious = Math.max(
    0.01,
    1 - suspiciousToAttack - suspiciousToMitigation - suspiciousToSecure,
  );

  const attackToAttack = clamp(0.45 + riskScore * 0.34, 0.45, 0.92);
  const attackToMitigation = clamp(0.2 + (1 - riskScore) * 0.27, 0.2, 0.55);
  const attackToSecure = Math.max(0.01, 1 - attackToAttack - attackToMitigation);

  const mitigationToSecure = clamp(0.5 + (1 - riskScore) * 0.35, 0.5, 0.92);
  const mitigationToSuspicious = clamp(0.07 + riskScore * 0.2, 0.07, 0.35);
  const mitigationToAttack = clamp(0.02 + riskScore * 0.14, 0.02, 0.24);
  const mitigationToMitigation = Math.max(
    0.01,
    1 - mitigationToSecure - mitigationToSuspicious - mitigationToAttack,
  );

  return [
    normalizeRow([secureToSecure, secureToSuspicious, secureToAttack, secureToMitigation]),
    normalizeRow([suspiciousToSecure, suspiciousToSuspicious, suspiciousToAttack, suspiciousToMitigation]),
    normalizeRow([attackToSecure, 0, attackToAttack, attackToMitigation]),
    normalizeRow([mitigationToSecure, mitigationToSuspicious, mitigationToAttack, mitigationToMitigation]),
  ];
}

function buildInitialDistribution(riskScore: number, isAttack: boolean) {
  if (isAttack) {
    return normalizeRow([0.05, 0.2, 0.68, 0.07]);
  }
  if (riskScore > 0.62) {
    return normalizeRow([0.28, 0.52, 0.12, 0.08]);
  }
  if (riskScore > 0.35) {
    return normalizeRow([0.58, 0.27, 0.05, 0.1]);
  }
  return normalizeRow([0.82, 0.13, 0.01, 0.04]);
}

function multiplyDistribution(distribution: number[], matrix: number[][]) {
  const next = Array.from({ length: STATES.length }, () => 0);
  for (let i = 0; i < STATES.length; i += 1) {
    for (let j = 0; j < STATES.length; j += 1) {
      next[j] += distribution[i] * matrix[i][j];
    }
  }
  return next;
}

function makeAbsorbing(matrix: number[][], targetState: number) {
  return matrix.map((row, index) => {
    if (index !== targetState) return [...row];
    return row.map((_, column) => (column === targetState ? 1 : 0));
  });
}

function boundedReachability(initialDistribution: number[], matrix: number[][], targetState: number, horizon: number) {
  const absorbing = makeAbsorbing(matrix, targetState);
  let distribution = [...initialDistribution];
  for (let step = 0; step < horizon; step += 1) {
    distribution = multiplyDistribution(distribution, absorbing);
  }
  return clamp(distribution[targetState], 0, 1);
}

function viterbiLikelyAttackPath(initialDistribution: number[], matrix: number[][], horizon: number) {
  const stateCount = STATES.length;
  const scores: number[][] = Array.from({ length: horizon + 1 }, () =>
    Array.from({ length: stateCount }, () => -Infinity),
  );
  const parents: number[][] = Array.from({ length: horizon + 1 }, () => Array.from({ length: stateCount }, () => -1));

  for (let state = 0; state < stateCount; state += 1) {
    scores[0][state] = Math.log(Math.max(initialDistribution[state], 1e-12));
  }

  for (let step = 1; step <= horizon; step += 1) {
    for (let current = 0; current < stateCount; current += 1) {
      for (let previous = 0; previous < stateCount; previous += 1) {
        const transition = Math.log(Math.max(matrix[previous][current], 1e-12));
        const candidate = scores[step - 1][previous] + transition;
        if (candidate > scores[step][current]) {
          scores[step][current] = candidate;
          parents[step][current] = previous;
        }
      }
    }
  }

  let bestStep = 1;
  let bestScore = scores[1][ATTACK];
  for (let step = 2; step <= horizon; step += 1) {
    if (scores[step][ATTACK] > bestScore) {
      bestScore = scores[step][ATTACK];
      bestStep = step;
    }
  }

  const pathIndices: number[] = [];
  let current = ATTACK;
  for (let step = bestStep; step >= 0; step -= 1) {
    pathIndices.push(current);
    current = parents[step][current];
    if (current < 0 && step > 0) {
      break;
    }
  }
  pathIndices.reverse();

  return {
    states: pathIndices.map((index) => STATES[index]),
    probability: Number(Math.exp(bestScore).toFixed(6)),
  };
}

function buildProperty(
  id: string,
  formula: string,
  description: string,
  value: number,
  comparator: ">=" | "<=",
  threshold: number,
): ModelCheckingProperty {
  const roundedValue = Number(value.toFixed(4));
  const satisfied = comparator === ">=" ? roundedValue >= threshold : roundedValue <= threshold;
  return {
    id,
    formula,
    description,
    value: roundedValue,
    comparator,
    threshold,
    satisfied,
  };
}

export function runProbabilisticModelCheck(assessment: BaseSecurityAssessment): FormalVerificationResult {
  const transitionMatrix = buildTransitionMatrix(assessment.riskScore, assessment.isAttack);
  const initialDistribution = buildInitialDistribution(assessment.riskScore, assessment.isAttack);

  const attackReach5 = boundedReachability(initialDistribution, transitionMatrix, ATTACK, 5);
  const safe8 = 1 - boundedReachability(initialDistribution, transitionMatrix, ATTACK, 8);
  const mitigationReach6 = boundedReachability(initialDistribution, transitionMatrix, MITIGATION, 6);

  const properties: ModelCheckingProperty[] = [
    buildProperty(
      "P1",
      "P<=0.30 [ F<=5 Attack ]",
      "Bounded attack reachability in 5 steps",
      attackReach5,
      "<=",
      0.3,
    ),
    buildProperty(
      "P2",
      "P>=0.70 [ G<=8 !Attack ]",
      "Safety over an 8-step horizon",
      safe8,
      ">=",
      0.7,
    ),
    buildProperty(
      "P3",
      "P>=0.60 [ F<=6 Mitigation ]",
      "Controller can reach mitigation quickly",
      mitigationReach6,
      ">=",
      0.6,
    ),
  ];

  const failed = properties.filter((property) => !property.satisfied).length;
  const verdict = failed === 0 ? "verified" : failed >= 2 || assessment.isAttack ? "violated" : "warning";

  return {
    engine: "dtmc-pmc-v1",
    verdict,
    states: [...STATES],
    transitionMatrix: transitionMatrix.map((row) => row.map((value) => Number(value.toFixed(4)))),
    initialDistribution: initialDistribution.map((value) => Number(value.toFixed(4))),
    properties,
    likelyAttackPath: viterbiLikelyAttackPath(initialDistribution, transitionMatrix, 6),
  };
}
