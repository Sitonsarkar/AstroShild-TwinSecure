
import type { CANData, SyntheticCanSample, TelemetryFrame, TrafficScenario, VehicleSensors } from "../types/security.ts";

const MAX_CAN_ID = 2047;

export const AVAILABLE_SCENARIOS: TrafficScenario[] = ["normal", "dos", "spoofing", "fuzzing"];

function randomInt(min: number, max: number) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function randomFloat(min: number, max: number) {
  return Math.random() * (max - min) + min;
}

function chance(probability: number) {
  return Math.random() < probability;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function pick<T>(values: T[]) {
  return values[randomInt(0, values.length - 1)];
}

function randomScenario(): TrafficScenario {
  const roll = Math.random();
  if (roll < 0.65) return "normal";
  if (roll < 0.78) return "dos";
  if (roll < 0.9) return "spoofing";
  return "fuzzing";
}

function normalPayload() {
  const center = randomInt(30, 220);
  return Array.from({ length: 8 }, () => clamp(center + randomInt(-45, 45), 0, 255));
}

function dosPayload() {
  if (chance(0.65)) {
    const repeated = pick([0, 255, 127]);
    return Array.from({ length: 8 }, () => repeated);
  }
  return [255, 0, 255, 0, 255, 0, 255, 0];
}

function spoofingPayload() {
  return pick([
    [255, 255, 0, 0, 255, 255, 0, 0],
    [0, 16, 32, 48, 64, 80, 96, 112],
    [170, 85, 170, 85, 170, 85, 170, 85],
  ]);
}

function fuzzingPayload() {
  return Array.from({ length: 8 }, () => randomInt(0, 255));
}

function generateCanDataForScenario(scenario: TrafficScenario): CANData {
  if (scenario === "normal") {
    return {
      id_mf: randomInt(32, 1900),
      dlc: chance(0.97) ? 8 : randomInt(6, 8),
      payload: normalPayload(),
      td_ts_mf: randomFloat(0.003, 0.018),
      td_id_mf: randomFloat(0.004, 0.045),
    };
  }

  if (scenario === "dos") {
    return {
      id_mf: pick([0, 1, 2, 291, MAX_CAN_ID]),
      dlc: chance(0.25) ? 0 : 8,
      payload: dosPayload(),
      td_ts_mf: randomFloat(0.00005, 0.0008),
      td_id_mf: randomFloat(0.0, 0.0015),
    };
  }

  if (scenario === "spoofing") {
    return {
      id_mf: pick([16, 32, 48, 512, 1024, 1536, 2046]),
      dlc: 8,
      payload: spoofingPayload(),
      td_ts_mf: randomFloat(0.002, 0.012),
      td_id_mf: randomFloat(0.03, 0.12),
    };
  }

  return {
    id_mf: randomInt(0, MAX_CAN_ID),
    dlc: randomInt(0, 8),
    payload: fuzzingPayload(),
    td_ts_mf: randomFloat(0.0002, 0.03),
    td_id_mf: randomFloat(0.0, 0.2),
  };
}

function generateSensorSuiteForScenario(scenario: TrafficScenario): VehicleSensors {
  if (scenario === "normal") {
    return {
      speed: randomFloat(54, 94),
      coolantTemp: randomFloat(88, 102),
      engineRpm: randomFloat(1300, 3200),
      throttlePosition: randomFloat(10, 38),
      brakePressure: randomFloat(4, 22),
      steeringAngle: randomFloat(-12, 12),
      batteryVoltage: randomFloat(13.3, 14.4),
      fuelLevel: randomFloat(38, 84),
      yawRate: randomFloat(-2.2, 2.2),
      intakeAirTemp: randomFloat(18, 35),
    };
  }

  if (scenario === "dos") {
    return {
      speed: randomFloat(32, 102),
      coolantTemp: randomFloat(94, 112),
      engineRpm: randomFloat(1200, 3900),
      throttlePosition: randomFloat(5, 74),
      brakePressure: randomFloat(0, 46),
      steeringAngle: randomFloat(-26, 26),
      batteryVoltage: randomFloat(12.2, 14.7),
      fuelLevel: randomFloat(30, 80),
      yawRate: randomFloat(-4.5, 4.5),
      intakeAirTemp: randomFloat(20, 46),
    };
  }

  if (scenario === "spoofing") {
    return {
      speed: randomFloat(58, 128),
      coolantTemp: randomFloat(92, 109),
      engineRpm: chance(0.4) ? randomFloat(900, 1500) : randomFloat(2500, 5100),
      throttlePosition: randomFloat(8, 72),
      brakePressure: randomFloat(2, 52),
      steeringAngle: randomFloat(-34, 34),
      batteryVoltage: randomFloat(12.4, 14.8),
      fuelLevel: randomFloat(26, 76),
      yawRate: randomFloat(-6, 6),
      intakeAirTemp: randomFloat(21, 49),
    };
  }

  return {
    speed: randomFloat(12, 142),
    coolantTemp: randomFloat(76, 122),
    engineRpm: randomFloat(700, 6200),
    throttlePosition: randomFloat(0, 100),
    brakePressure: randomFloat(0, 100),
    steeringAngle: randomFloat(-48, 48),
    batteryVoltage: randomFloat(11.4, 15.2),
    fuelLevel: randomFloat(8, 95),
    yawRate: randomFloat(-8, 8),
    intakeAirTemp: randomFloat(10, 58),
  };
}

export function generateSyntheticDataset(sampleCount = 2500): SyntheticCanSample[] {
  const dataset: SyntheticCanSample[] = [];
  for (let i = 0; i < sampleCount; i += 1) {
    const scenario = randomScenario();
    const canData = generateCanDataForScenario(scenario);
    const sensors = generateSensorSuiteForScenario(scenario);
    dataset.push({
      ...canData,
      sensors,
      scenario,
      label: scenario === "normal" ? 0 : 1,
    });
  }
  return dataset;
}

export function generateTelemetryFrame(forcedScenario?: TrafficScenario): TelemetryFrame {
  const scenario = forcedScenario ?? randomScenario();
  const canBus = generateCanDataForScenario(scenario);
  const sensors = generateSensorSuiteForScenario(scenario);

  return {
    timestamp: Date.now(),
    speed: Number(sensors.speed.toFixed(2)),
    coolantTemp: Number(sensors.coolantTemp.toFixed(2)),
    sensors: {
      speed: Number(sensors.speed.toFixed(2)),
      coolantTemp: Number(sensors.coolantTemp.toFixed(2)),
      engineRpm: Number(sensors.engineRpm.toFixed(2)),
      throttlePosition: Number(sensors.throttlePosition.toFixed(2)),
      brakePressure: Number(sensors.brakePressure.toFixed(2)),
      steeringAngle: Number(sensors.steeringAngle.toFixed(2)),
      batteryVoltage: Number(sensors.batteryVoltage.toFixed(2)),
      fuelLevel: Number(sensors.fuelLevel.toFixed(2)),
      yawRate: Number(sensors.yawRate.toFixed(2)),
      intakeAirTemp: Number(sensors.intakeAirTemp.toFixed(2)),
    },
    indicatorStatus: chance(0.5) ? "active" : "inactive",
    scenario,
    simulatedAttack: scenario !== "normal",
    canBus,
  };
}

export function parseScenario(value?: string): TrafficScenario | undefined {
  if (!value) return undefined;
  const normalized = value.toLowerCase();
  if (AVAILABLE_SCENARIOS.includes(normalized as TrafficScenario)) {
    return normalized as TrafficScenario;
  }
  return undefined;
}
