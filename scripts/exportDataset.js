import fs from "fs";

function randomInt(min, max) {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}
function randomFloat(min, max) {
  return Math.random() * (max - min) + min;
}
function chance(p) {
  return Math.random() < p;
}
function clamp(v, a, b) {
  return Math.min(Math.max(v, a), b);
}
function pick(values) {
  return values[randomInt(0, values.length - 1)];
}

function randomScenario() {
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

const MAX_CAN_ID = 2047;
function generateCanDataForScenario(scenario) {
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

function generateSensorSuiteForScenario(scenario) {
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

function generateSyntheticDataset(sampleCount = 2500) {
  const dataset = [];
  for (let i = 0; i < sampleCount; i += 1) {
    const scenario = randomScenario();
    const canData = generateCanDataForScenario(scenario);
    const sensors = generateSensorSuiteForScenario(scenario);
    dataset.push({ ...canData, sensors, scenario, label: scenario === "normal" ? 0 : 1 });
  }
  return dataset;
}

function toCsv(dataset) {
  const headers = [
    "id_mf",
    "dlc",
    "payload",
    "td_ts_mf",
    "td_id_mf",
    "speed",
    "coolantTemp",
    "engineRpm",
    "throttlePosition",
    "brakePressure",
    "steeringAngle",
    "batteryVoltage",
    "fuelLevel",
    "yawRate",
    "intakeAirTemp",
    "scenario",
    "label",
  ];
  const rows = [headers.join(",")];
  for (const r of dataset) {
    const row = [
      r.id_mf,
      r.dlc,
      JSON.stringify(r.payload),
      r.td_ts_mf,
      r.td_id_mf,
      r.sensors.speed,
      r.sensors.coolantTemp,
      r.sensors.engineRpm,
      r.sensors.throttlePosition,
      r.sensors.brakePressure,
      r.sensors.steeringAngle,
      r.sensors.batteryVoltage,
      r.sensors.fuelLevel,
      r.sensors.yawRate,
      r.sensors.intakeAirTemp,
      r.scenario,
      r.label,
    ];
    rows.push(row.map((c) => (typeof c === "string" ? `"${c.replace(/"/g, '""')}"` : c)).join(","));
  }
  return rows.join("\n");
}

const sampleCount = Number(process.argv[2]) || 2500;
const dataset = generateSyntheticDataset(sampleCount);
const csv = toCsv(dataset);
fs.writeFileSync("dataset.csv", csv, "utf8");
console.log(`Wrote dataset.csv with ${dataset.length} samples`);
