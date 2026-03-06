import { generateSyntheticDataset } from "./canDataset.ts";
import type {
  AttackType,
  BaseSecurityAssessment,
  CANData,
  DatasetStats,
  RiskLevel,
  ShapValue,
  SyntheticCanSample,
  TrafficScenario,
  VehicleSensors,
} from "../types/security.ts";

const FEATURE_KEYS = [
  "burstRate",
  "timingJitter",
  "idVolatility",
  "dlcMismatch",
  "entropyDrop",
  "payloadRepetition",
  "idExtremity",
  "payloadDispersion",
  "payloadMeanShift",
  "byteTransitionVariance",
  "rpmLoadMismatch",
  "throttleBrakeConflict",
  "steeringYawMismatch",
  "voltageDeviation",
  "thermalStress",
  "fuelDrainAnomaly",
  "intakeTempStress",
  "speedRpmAnomaly",
] as const;

const FEATURE_LABELS: Record<(typeof FEATURE_KEYS)[number], string> = {
  burstRate: "Burst Rate",
  timingJitter: "Timing Jitter",
  idVolatility: "ID Volatility",
  dlcMismatch: "DLC Mismatch",
  entropyDrop: "Entropy Drop",
  payloadRepetition: "Payload Repetition",
  idExtremity: "ID Extremity",
  payloadDispersion: "Payload Dispersion",
  payloadMeanShift: "Payload Mean Shift",
  byteTransitionVariance: "Byte Transition Variance",
  rpmLoadMismatch: "RPM-Load Mismatch",
  throttleBrakeConflict: "Throttle-Brake Conflict",
  steeringYawMismatch: "Steering-Yaw Mismatch",
  voltageDeviation: "Voltage Deviation",
  thermalStress: "Thermal Stress",
  fuelDrainAnomaly: "Fuel Drain Anomaly",
  intakeTempStress: "Intake Temp Stress",
  speedRpmAnomaly: "Speed-RPM Anomaly",
};

const CLASS_LABELS: TrafficScenario[] = ["normal", "dos", "spoofing", "fuzzing"];
const NORMAL_CLASS_INDEX = 0;

const MODEL_VERSION = "aurora-guardian-dnn-v1";
const DETECTOR = "AURORA-GUARDIAN sensor-fusion deep-neural-net";

const HIDDEN_LAYER_1 = 24;
const HIDDEN_LAYER_2 = 14;
const TRAINING_EPOCHS = 260;
const LEARNING_RATE = 0.031;
const L2_REGULARIZATION = 0.001;

const DEFAULT_SENSORS: VehicleSensors = {
  speed: 72,
  coolantTemp: 95,
  engineRpm: 2300,
  throttlePosition: 26,
  brakePressure: 12,
  steeringAngle: 0,
  batteryVoltage: 13.8,
  fuelLevel: 55,
  yawRate: 0.5,
  intakeAirTemp: 29,
};

interface DeepModelState {
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
  w3: number[][];
  b3: number[];
  featureMeans: number[];
  featureStds: number[];
  baseline: number[];
  datasetStats: DatasetStats;
}

interface ForwardPass {
  z1: number[];
  a1: number[];
  z2: number[];
  a2: number[];
  probs: number[];
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function relu(value: number) {
  return value > 0 ? value : 0;
}

function reluDerivative(value: number) {
  return value > 0 ? 1 : 0;
}

function softmax(values: number[]) {
  const max = Math.max(...values);
  const shifted = values.map((value) => Math.exp(value - max));
  const total = shifted.reduce((sum, value) => sum + value, 0);
  if (total <= 0) return values.map(() => 1 / values.length);
  return shifted.map((value) => value / total);
}

function argMax(values: number[]) {
  let bestIndex = 0;
  for (let i = 1; i < values.length; i += 1) {
    if (values[i] > values[bestIndex]) bestIndex = i;
  }
  return bestIndex;
}

function mean(values: number[]) {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

function stdDev(values: number[]) {
  if (values.length <= 1) return 0;
  const avg = mean(values);
  const variance = values.reduce((sum, value) => sum + (value - avg) ** 2, 0) / values.length;
  return Math.sqrt(variance);
}

function normalizedEntropy(payload: number[]) {
  if (payload.length === 0) return 0;
  const counts = new Map<number, number>();
  for (const byte of payload) {
    counts.set(byte, (counts.get(byte) ?? 0) + 1);
  }
  let entropy = 0;
  for (const count of counts.values()) {
    const p = count / payload.length;
    entropy -= p * Math.log2(p);
  }
  const maxEntropy = Math.log2(Math.max(payload.length, 2));
  return maxEntropy === 0 ? 0 : entropy / maxEntropy;
}

function repetitionRatio(payload: number[]) {
  if (payload.length === 0) return 0;
  return 1 - new Set(payload).size / payload.length;
}

function byteTransitionVariance(payload: number[]) {
  if (payload.length <= 1) return 0;
  const deltas: number[] = [];
  for (let i = 1; i < payload.length; i += 1) {
    deltas.push(Math.abs(payload[i] - payload[i - 1]));
  }
  return stdDev(deltas) / 128;
}

function normalizeSensors(sensorInput?: Partial<VehicleSensors>): VehicleSensors {
  return {
    speed: clamp(sensorInput?.speed ?? DEFAULT_SENSORS.speed, 0, 220),
    coolantTemp: clamp(sensorInput?.coolantTemp ?? DEFAULT_SENSORS.coolantTemp, 40, 140),
    engineRpm: clamp(sensorInput?.engineRpm ?? DEFAULT_SENSORS.engineRpm, 0, 9000),
    throttlePosition: clamp(sensorInput?.throttlePosition ?? DEFAULT_SENSORS.throttlePosition, 0, 100),
    brakePressure: clamp(sensorInput?.brakePressure ?? DEFAULT_SENSORS.brakePressure, 0, 100),
    steeringAngle: clamp(sensorInput?.steeringAngle ?? DEFAULT_SENSORS.steeringAngle, -90, 90),
    batteryVoltage: clamp(sensorInput?.batteryVoltage ?? DEFAULT_SENSORS.batteryVoltage, 9, 16),
    fuelLevel: clamp(sensorInput?.fuelLevel ?? DEFAULT_SENSORS.fuelLevel, 0, 100),
    yawRate: clamp(sensorInput?.yawRate ?? DEFAULT_SENSORS.yawRate, -12, 12),
    intakeAirTemp: clamp(sensorInput?.intakeAirTemp ?? DEFAULT_SENSORS.intakeAirTemp, -10, 80),
  };
}

export function extractModelFeatures(canData: CANData, sensorInput?: VehicleSensors) {
  const sensors = normalizeSensors(sensorInput);

  const entropy = normalizedEntropy(canData.payload);
  const payloadStd = stdDev(canData.payload);
  const idNorm = clamp(canData.id_mf / 2047, 0, 1);
  const payloadMean = mean(canData.payload) / 255;

  const speedNorm = clamp(sensors.speed / 160, 0, 1.6);
  const rpmNorm = clamp(sensors.engineRpm / 7000, 0, 1.6);
  const throttleNorm = clamp(sensors.throttlePosition / 100, 0, 1);
  const brakeNorm = clamp(sensors.brakePressure / 100, 0, 1);
  const steeringNorm = clamp(Math.abs(sensors.steeringAngle) / 45, 0, 2);
  const yawNorm = clamp(Math.abs(sensors.yawRate) / 8, 0, 2);
  const voltageDeviation = clamp(Math.abs(sensors.batteryVoltage - 13.8) / 2.2, 0, 2);
  const coolantNorm = clamp((sensors.coolantTemp - 85) / 45, 0, 2);
  const intakeNorm = clamp((sensors.intakeAirTemp - 20) / 35, 0, 2);
  const fuelNorm = clamp(sensors.fuelLevel / 100, 0, 1);

  const burstRate = clamp((0.01 - canData.td_ts_mf) / 0.01, 0, 2);
  const timingJitter = clamp(Math.abs(canData.td_ts_mf - 0.0075) / 0.012, 0, 2);
  const idVolatility = clamp(canData.td_id_mf / 0.05, 0, 4);
  const dlcMismatch = clamp(Math.abs(canData.dlc - 8) / 8, 0, 1);
  const entropyDrop = clamp((0.9 - entropy) / 0.9, 0, 2);
  const payloadRepetition = clamp(repetitionRatio(canData.payload), 0, 1);
  const idExtremity = clamp(Math.abs(idNorm - 0.5) * 2, 0, 1);
  const payloadDispersion = clamp(payloadStd / 85, 0, 2);
  const payloadMeanShift = clamp(Math.abs(payloadMean - 0.5) * 2, 0, 1);
  const transitionVariance = clamp(byteTransitionVariance(canData.payload), 0, 1.5);

  const rpmLoadMismatch = clamp(Math.abs((rpmNorm + throttleNorm * 0.4) - (speedNorm * 0.95)), 0, 2);
  const throttleBrakeConflict = clamp(Math.max(0, throttleNorm + brakeNorm - 0.95), 0, 1.5);
  const steeringYawMismatch = clamp(Math.abs((steeringNorm * 0.72) - yawNorm), 0, 2);
  const thermalStress = clamp(coolantNorm * 0.8 + intakeNorm * 0.45, 0, 2.3);
  const fuelDrainAnomaly = clamp((1 - fuelNorm) * throttleNorm * 1.5, 0, 1.5);
  const intakeTempStress = clamp((sensors.intakeAirTemp - 35) / 20, 0, 2);
  const speedRpmAnomaly = clamp(Math.abs((sensors.speed / Math.max(sensors.engineRpm, 300)) * 110 - 1.9), 0, 3);

  return [
    burstRate,
    timingJitter,
    idVolatility,
    dlcMismatch,
    entropyDrop,
    payloadRepetition,
    idExtremity,
    payloadDispersion,
    payloadMeanShift,
    transitionVariance,
    rpmLoadMismatch,
    throttleBrakeConflict,
    steeringYawMismatch,
    voltageDeviation,
    thermalStress,
    fuelDrainAnomaly,
    intakeTempStress,
    speedRpmAnomaly,
  ];
}

function featureValue(features: number[], key: (typeof FEATURE_KEYS)[number]) {
  const index = FEATURE_KEYS.indexOf(key);
  return index >= 0 ? features[index] : 0;
}

function scenarioToClassIndex(scenario: TrafficScenario) {
  return CLASS_LABELS.indexOf(scenario);
}

function classToAttackType(classIndex: number): AttackType {
  const label = CLASS_LABELS[classIndex] ?? "normal";
  return label === "normal" ? "normal" : label;
}

function randomWeight() {
  return (Math.random() - 0.5) * 0.32;
}

function makeMatrix(rows: number, cols: number, valueFactory: () => number) {
  return Array.from({ length: rows }, () => Array.from({ length: cols }, valueFactory));
}

function makeVector(length: number, valueFactory: () => number) {
  return Array.from({ length }, valueFactory);
}

function shuffle<T>(values: T[]) {
  const shuffled = [...values];
  for (let i = shuffled.length - 1; i > 0; i -= 1) {
    const j = Math.floor(Math.random() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }
  return shuffled;
}

export function normalizeFeatureVector(features: number[], means: number[], stds: number[]) {
  return features.map((value, index) => (value - means[index]) / stds[index]);
}

export function extractAndNormalize(canData: CANData, sensorInput?: VehicleSensors) {
  const raw = extractModelFeatures(canData, sensorInput);
  const normalized = normalizeFeatureVector(raw, MODEL_STATE.featureMeans, MODEL_STATE.featureStds);
  return { raw, normalized };
}

function calculateFeatureStats(featureRows: number[][]) {
  const featureCount = FEATURE_KEYS.length;
  const means = Array.from({ length: featureCount }, (_, index) => mean(featureRows.map((row) => row[index])));
  const stds = Array.from({ length: featureCount }, (_, index) =>
    Math.max(stdDev(featureRows.map((row) => row[index])), 1e-4),
  );
  return { means, stds };
}

function forward(model: DeepModelState, features: number[]): ForwardPass {
  const z1 = model.w1.map((row, index) => row.reduce((sum, weight, col) => sum + weight * features[col], model.b1[index]));
  const a1 = z1.map(relu);

  const z2 = model.w2.map((row, index) => row.reduce((sum, weight, col) => sum + weight * a1[col], model.b2[index]));
  const a2 = z2.map(relu);

  const z3 = model.w3.map((row, index) => row.reduce((sum, weight, col) => sum + weight * a2[col], model.b3[index]));
  const probs = softmax(z3);

  return { z1, a1, z2, a2, probs };
}

function trainDeepModel(dataset: SyntheticCanSample[]): DeepModelState {
  const prepared = shuffle(
    dataset.map((sample) => ({
      features: extractModelFeatures(sample, sample.sensors),
      classIndex: scenarioToClassIndex(sample.scenario),
    })),
  );

  const splitIndex = Math.floor(prepared.length * 0.8);
  const trainRaw = prepared.slice(0, splitIndex);
  const validationRaw = prepared.slice(splitIndex);

  const { means, stds } = calculateFeatureStats(trainRaw.map((sample) => sample.features));
  const trainSet = trainRaw.map((sample) => ({
    ...sample,
    features: normalizeFeatureVector(sample.features, means, stds),
  }));
  const validationSet = validationRaw.map((sample) => ({
    ...sample,
    features: normalizeFeatureVector(sample.features, means, stds),
  }));

  const inputSize = FEATURE_KEYS.length;
  const outputSize = CLASS_LABELS.length;

  const model: DeepModelState = {
    w1: makeMatrix(HIDDEN_LAYER_1, inputSize, randomWeight),
    b1: makeVector(HIDDEN_LAYER_1, () => 0),
    w2: makeMatrix(HIDDEN_LAYER_2, HIDDEN_LAYER_1, randomWeight),
    b2: makeVector(HIDDEN_LAYER_2, () => 0),
    w3: makeMatrix(outputSize, HIDDEN_LAYER_2, randomWeight),
    b3: makeVector(outputSize, () => 0),
    featureMeans: means,
    featureStds: stds,
    baseline: makeVector(inputSize, () => 0),
    datasetStats: {
      sampleCount: dataset.length,
      attackRatio: 0,
      validationAccuracy: 0,
      deepLearningEpochs: TRAINING_EPOCHS,
    },
  };

  let learningRate = LEARNING_RATE;

  for (let epoch = 0; epoch < TRAINING_EPOCHS; epoch += 1) {
    const gradW1 = makeMatrix(HIDDEN_LAYER_1, inputSize, () => 0);
    const gradB1 = makeVector(HIDDEN_LAYER_1, () => 0);
    const gradW2 = makeMatrix(HIDDEN_LAYER_2, HIDDEN_LAYER_1, () => 0);
    const gradB2 = makeVector(HIDDEN_LAYER_2, () => 0);
    const gradW3 = makeMatrix(outputSize, HIDDEN_LAYER_2, () => 0);
    const gradB3 = makeVector(outputSize, () => 0);

    for (const sample of trainSet) {
      const pass = forward(model, sample.features);
      const dz3 = [...pass.probs];
      dz3[sample.classIndex] -= 1;

      for (let out = 0; out < outputSize; out += 1) {
        gradB3[out] += dz3[out];
        for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
          gradW3[out][h2] += dz3[out] * pass.a2[h2];
        }
      }

      const da2 = makeVector(HIDDEN_LAYER_2, () => 0);
      for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
        for (let out = 0; out < outputSize; out += 1) {
          da2[h2] += model.w3[out][h2] * dz3[out];
        }
      }

      const dz2 = da2.map((value, index) => value * reluDerivative(pass.z2[index]));
      for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
        gradB2[h2] += dz2[h2];
        for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
          gradW2[h2][h1] += dz2[h2] * pass.a1[h1];
        }
      }

      const da1 = makeVector(HIDDEN_LAYER_1, () => 0);
      for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
        for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
          da1[h1] += model.w2[h2][h1] * dz2[h2];
        }
      }

      const dz1 = da1.map((value, index) => value * reluDerivative(pass.z1[index]));
      for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
        gradB1[h1] += dz1[h1];
        for (let input = 0; input < inputSize; input += 1) {
          gradW1[h1][input] += dz1[h1] * sample.features[input];
        }
      }
    }

    const scale = 1 / Math.max(trainSet.length, 1);

    for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
      model.b1[h1] -= learningRate * gradB1[h1] * scale;
      for (let input = 0; input < inputSize; input += 1) {
        const update = gradW1[h1][input] * scale + L2_REGULARIZATION * model.w1[h1][input];
        model.w1[h1][input] -= learningRate * update;
      }
    }

    for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
      model.b2[h2] -= learningRate * gradB2[h2] * scale;
      for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
        const update = gradW2[h2][h1] * scale + L2_REGULARIZATION * model.w2[h2][h1];
        model.w2[h2][h1] -= learningRate * update;
      }
    }

    for (let out = 0; out < outputSize; out += 1) {
      model.b3[out] -= learningRate * gradB3[out] * scale;
      for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
        const update = gradW3[out][h2] * scale + L2_REGULARIZATION * model.w3[out][h2];
        model.w3[out][h2] -= learningRate * update;
      }
    }

    if ((epoch + 1) % 85 === 0) {
      learningRate *= 0.82;
    }
  }

  let validationCorrect = 0;
  for (const sample of validationSet) {
    const probabilities = forward(model, sample.features).probs;
    const predictedAttack = argMax(probabilities) !== NORMAL_CLASS_INDEX;
    const actualAttack = sample.classIndex !== NORMAL_CLASS_INDEX;
    if (predictedAttack === actualAttack) validationCorrect += 1;
  }

  const normalTrain = trainSet.filter((sample) => sample.classIndex === NORMAL_CLASS_INDEX);
  model.baseline = Array.from({ length: FEATURE_KEYS.length }, (_, index) =>
    mean(normalTrain.map((sample) => sample.features[index])),
  );

  model.datasetStats = {
    sampleCount: dataset.length,
    attackRatio: Number((dataset.filter((sample) => sample.label === 1).length / Math.max(dataset.length, 1)).toFixed(3)),
    validationAccuracy: Number((validationSet.length === 0 ? 0 : validationCorrect / validationSet.length).toFixed(3)),
    deepLearningEpochs: TRAINING_EPOCHS,
  };

  return model;
}

const MODEL_STATE = trainDeepModel(generateSyntheticDataset(4600));

function evaluateRules(canData: CANData, features: number[]) {
  const ruleHits: string[] = [];
  let ruleScore = 0;

  const burstRate = featureValue(features, "burstRate");
  const idVolatility = featureValue(features, "idVolatility");
  const dlcMismatch = featureValue(features, "dlcMismatch");
  const entropyDrop = featureValue(features, "entropyDrop");
  const payloadRepetition = featureValue(features, "payloadRepetition");
  const payloadDispersion = featureValue(features, "payloadDispersion");
  const throttleBrakeConflict = featureValue(features, "throttleBrakeConflict");
  const voltageDeviation = featureValue(features, "voltageDeviation");
  const thermalStress = featureValue(features, "thermalStress");
  const speedRpmAnomaly = featureValue(features, "speedRpmAnomaly");

  if (canData.td_ts_mf < 0.0009 && canData.td_id_mf < 0.002) {
    ruleHits.push("burst_flooding");
    ruleScore += 0.42;
  }
  if (canData.dlc === 0 || canData.dlc > 8) {
    ruleHits.push("invalid_dlc");
    ruleScore += 0.3;
  }
  if (entropyDrop > 0.62 && payloadRepetition > 0.72) {
    ruleHits.push("low_entropy_payload");
    ruleScore += 0.22;
  }
  if (payloadDispersion > 1.3 && dlcMismatch > 0.1) {
    ruleHits.push("fuzzing_signature");
    ruleScore += 0.18;
  }
  if (throttleBrakeConflict > 0.45 && speedRpmAnomaly > 0.8) {
    ruleHits.push("control_signal_conflict");
    ruleScore += 0.2;
  }
  if (voltageDeviation > 0.7) {
    ruleHits.push("power_instability");
    ruleScore += 0.1;
  }
  if (thermalStress > 1.15 && burstRate > 0.75) {
    ruleHits.push("thermal_burst_anomaly");
    ruleScore += 0.14;
  }
  if (idVolatility > 1.8 && speedRpmAnomaly > 1) {
    ruleHits.push("spoofed_dynamic_state");
    ruleScore += 0.12;
  }

  return {
    ruleHits,
    ruleScore: clamp(ruleScore, 0, 1),
  };
}

function getRiskLevel(riskScore: number): RiskLevel {
  if (riskScore < 0.3) return "low";
  if (riskScore < 0.55) return "guarded";
  if (riskScore < 0.78) return "high";
  return "critical";
}

function gradientForClass(features: number[], classIndex: number) {
  const pass = forward(MODEL_STATE, features);
  const dz3 = CLASS_LABELS.map((_, index) => (index === classIndex ? 1 : 0));

  const da2 = makeVector(HIDDEN_LAYER_2, () => 0);
  for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
    for (let out = 0; out < CLASS_LABELS.length; out += 1) {
      da2[h2] += MODEL_STATE.w3[out][h2] * dz3[out];
    }
  }

  const dz2 = da2.map((value, index) => value * reluDerivative(pass.z2[index]));
  const da1 = makeVector(HIDDEN_LAYER_1, () => 0);
  for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
    for (let h2 = 0; h2 < HIDDEN_LAYER_2; h2 += 1) {
      da1[h1] += MODEL_STATE.w2[h2][h1] * dz2[h2];
    }
  }

  const dz1 = da1.map((value, index) => value * reluDerivative(pass.z1[index]));
  const gradX = makeVector(FEATURE_KEYS.length, () => 0);
  for (let input = 0; input < FEATURE_KEYS.length; input += 1) {
    for (let h1 = 0; h1 < HIDDEN_LAYER_1; h1 += 1) {
      gradX[input] += MODEL_STATE.w1[h1][input] * dz1[h1];
    }
  }
  return gradX;
}

function buildShapValues(features: number[], classIndex: number, rawFeatures: number[]) {
  const gradients = gradientForClass(features, classIndex);
  const values: ShapValue[] = FEATURE_KEYS.map((key, index) => {
    const contribution = gradients[index] * (features[index] - MODEL_STATE.baseline[index]);
    return {
      feature: FEATURE_LABELS[key],
      value: contribution,
      rawValue: Number(rawFeatures[index].toFixed(4)),
      baseline: Number((MODEL_STATE.baseline[index] * MODEL_STATE.featureStds[index] + MODEL_STATE.featureMeans[index]).toFixed(4)),
      direction: contribution >= 0 ? "up" : "down",
    };
  });

  const total = values.reduce((sum, entry) => sum + Math.abs(entry.value), 0);
  return values
    .map((entry) => ({
      ...entry,
      value: Number((total === 0 ? 0 : entry.value / total).toFixed(4)),
    }))
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
}

function inferAttackType(isAttack: boolean, probabilities: number[], ruleHits: string[]): AttackType {
  if (!isAttack) return "normal";

  if (ruleHits.includes("burst_flooding")) return "dos";
  if (ruleHits.includes("fuzzing_signature") || ruleHits.includes("invalid_dlc")) return "fuzzing";
  if (ruleHits.includes("spoofed_dynamic_state")) return "spoofing";

  const attackProbabilities = probabilities.slice(1);
  const predictedAttackClass = argMax(attackProbabilities) + 1;
  return classToAttackType(predictedAttackClass);
}

function buildExplanation(
  isAttack: boolean,
  attackType: AttackType,
  riskScore: number,
  probabilities: number[],
  ruleHits: string[],
  shapValues: ShapValue[],
) {
  const topSignals = shapValues
    .slice(0, 3)
    .map((entry) => entry.feature.toLowerCase())
    .join(", ");

  if (!isAttack) {
    return `AURORA-GUARDIAN marks this frame as benign with risk ${riskScore.toFixed(2)}. Stabilizing signals: ${topSignals}.`;
  }

  const attackConfidence = 1 - probabilities[NORMAL_CLASS_INDEX];
  const ruleText = ruleHits.length > 0 ? ` Rule hits: ${ruleHits.join(", ")}.` : "";
  return `AURORA-GUARDIAN detects ${attackType} behavior with attack confidence ${attackConfidence.toFixed(2)} and risk ${riskScore.toFixed(2)}. Top contributors: ${topSignals}.${ruleText}`;
}

export function assessDeepSecurity(canData: CANData, sensors?: VehicleSensors): BaseSecurityAssessment {
  const rawFeatures = extractModelFeatures(canData, sensors);
  const features = normalizeFeatureVector(rawFeatures, MODEL_STATE.featureMeans, MODEL_STATE.featureStds);
  const probabilities = forward(MODEL_STATE, features).probs;
  const deepAttackScore = clamp(1 - probabilities[NORMAL_CLASS_INDEX], 0, 1);
  const strongestAttackProbability = Math.max(...probabilities.slice(1));
  const { ruleHits, ruleScore } = evaluateRules(canData, rawFeatures);

  const blendedRisk = clamp(
    0.66 * deepAttackScore + 0.2 * ruleScore + 0.14 * strongestAttackProbability + (ruleHits.length > 1 ? 0.03 : 0),
    0,
    1,
  );

  const isAttack = blendedRisk >= 0.54 || ruleScore >= 0.66;
  const attackType = inferAttackType(isAttack, probabilities, ruleHits);
  const attackClassIndex = isAttack
    ? scenarioToClassIndex(attackType === "anomaly" ? "fuzzing" : (attackType as TrafficScenario))
    : NORMAL_CLASS_INDEX;
  const shapValues = buildShapValues(features, attackClassIndex, rawFeatures);

  const confidence = isAttack
    ? clamp(Math.max(blendedRisk, strongestAttackProbability), 0, 1)
    : clamp(Math.max(probabilities[NORMAL_CLASS_INDEX], 1 - blendedRisk), 0, 1);

  return {
    isAttack,
    confidence: Number(confidence.toFixed(3)),
    riskScore: Number(blendedRisk.toFixed(3)),
    riskLevel: getRiskLevel(blendedRisk),
    attackType,
    explanation: buildExplanation(isAttack, attackType, blendedRisk, probabilities, ruleHits, shapValues),
    shapValues,
    ruleHits,
    detector: DETECTOR,
    modelVersion: MODEL_VERSION,
    datasetStats: MODEL_STATE.datasetStats,
  };
}

export const assessHybridSecurity = assessDeepSecurity;
