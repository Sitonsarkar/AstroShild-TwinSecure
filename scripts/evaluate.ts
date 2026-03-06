import fs from "fs";
import path from "path";
import { parse } from "csv-parse/sync";
import { assessHybridSecurity, extractAndNormalize } from "../src/services/detectionEngine.ts";

function toNumber(v: any) {
  const n = Number(v);
  return Number.isNaN(n) ? 0 : n;
}

function makeCanData(row: any) {
  let payload: number[] = [];
  try {
    payload = JSON.parse(row.payload);
  } catch (e) {
    // fallback: try to remove surrounding quotes/brackets
    const cleaned = String(row.payload).replace(/^[\[\]"]+|[\[\]"]+$/g, "");
    payload = cleaned === "" ? [] : cleaned.split(/\s*,\s*/).map((x) => Number(x));
  }

  return {
    id_mf: toNumber(row.id_mf),
    dlc: toNumber(row.dlc),
    payload: payload.map((p) => Number(p)),
    td_ts_mf: toNumber(row.td_ts_mf),
    td_id_mf: toNumber(row.td_id_mf),
  } as any;
}

function makeSensors(row: any) {
  return {
    speed: toNumber(row.speed),
    coolantTemp: toNumber(row.coolantTemp),
    engineRpm: toNumber(row.engineRpm),
    throttlePosition: toNumber(row.throttlePosition),
    brakePressure: toNumber(row.brakePressure),
    steeringAngle: toNumber(row.steeringAngle),
    batteryVoltage: toNumber(row.batteryVoltage),
    fuelLevel: toNumber(row.fuelLevel),
    yawRate: toNumber(row.yawRate),
    intakeAirTemp: toNumber(row.intakeAirTemp),
  } as any;
}

function computeMetrics(tp: number, tn: number, fp: number, fn: number) {
  const precision = tp + fp === 0 ? 0 : tp / (tp + fp);
  const recall = tp + fn === 0 ? 0 : tp / (tp + fn);
  const accuracy = (tp + tn) / Math.max(tp + tn + fp + fn, 1);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  return { precision, recall, accuracy, f1 };
}

function main() {
  const csvPath = path.resolve(process.cwd(), "dataset.csv");
  if (!fs.existsSync(csvPath)) {
    console.error("dataset.csv not found in project root");
    process.exit(1);
  }

  const raw = fs.readFileSync(csvPath, "utf8");
  const records = parse(raw, { columns: true, skip_empty_lines: true });

  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;

  const rows = [] as any[];
  const featureRows: any[] = [];

  for (const row of records) {
    const can = makeCanData(row);
    const sensors = makeSensors(row);
    const assessment = assessHybridSecurity(can, sensors);
    const predicted = assessment.isAttack ? 1 : 0;
    const actual = Number(row.label) || 0;

    const feats = extractAndNormalize(can, sensors);
    featureRows.push({ raw: feats.raw, normalized: feats.normalized, scenario: row.scenario, label: actual });

    if (predicted === 1 && actual === 1) tp += 1;
    else if (predicted === 0 && actual === 0) tn += 1;
    else if (predicted === 1 && actual === 0) fp += 1;
    else if (predicted === 0 && actual === 1) fn += 1;

    rows.push({ predicted, actual, confidence: assessment.confidence, attackType: assessment.attackType, attackScore: Number((1 - (assessment as any).confidence).toFixed(4)) });
  }

  const metrics = computeMetrics(tp, tn, fp, fn);

  const report = {
    counts: { tp, tn, fp, fn, total: rows.length },
    metrics,
    generatedAt: new Date().toISOString(),
  } as any;

  const outDir = path.resolve(process.cwd(), "reports");
  if (!fs.existsSync(outDir)) fs.mkdirSync(outDir);
  const outPath = path.join(outDir, "evaluation.json");
  fs.writeFileSync(outPath, JSON.stringify(report, null, 2), "utf8");

  // write per-row predictions
  const predPath = path.join(outDir, "predictions.csv");
  const predHeader = "predicted,actual,confidence,attackType,attackScore\n";
  const predLines = rows.map((r) => `${r.predicted},${r.actual},${r.confidence},${r.attackType},${r.attackScore}`).join("\n");
  fs.writeFileSync(predPath, predHeader + predLines, "utf8");

  // write features CSV (raw and normalized)
  const featPath = path.join(outDir, "features.csv");
  const featHeader = [
    ...FEATURE_NAMES_PLACEHOLDER(),
    ...FEATURE_NAMES_PLACEHOLDER().map((n) => `norm_${n}`),
    "scenario",
    "label",
  ].join(",") + "\n";

  const featLines = featureRows
    .map((f) => {
      const raw = f.raw.map((v: number) => v.toFixed(6)).join(",");
      const norm = f.normalized.map((v: number) => v.toFixed(6)).join(",");
      return `${raw},${norm},${f.scenario},${f.label}`;
    })
    .join("\n");
  fs.writeFileSync(featPath, featHeader + featLines, "utf8");

  console.log(`Predictions written to ${predPath}`);
  console.log(`Features written to ${featPath}`);


function FEATURE_NAMES_PLACEHOLDER() {
  // keep list in sync with FEATURE_KEYS in detectionEngine
  return [
    "burstRate",
    "timingJitter",
    "idVolatility",
    "dlcMismatch",
    "entropyDrop",
    "payloadRepetition",
    "idExtremity",
    "payloadDispersion",
    "payloadMeanShift",
    "transitionVariance",
    "rpmLoadMismatch",
    "throttleBrakeConflict",
    "steeringYawMismatch",
    "voltageDeviation",
    "thermalStress",
    "fuelDrainAnomaly",
    "intakeTempStress",
    "speedRpmAnomaly",
  ];
}
  console.log("Evaluation complete. Summary:");
  console.log(`Total: ${rows.length}, TP=${tp}, TN=${tn}, FP=${fp}, FN=${fn}`);
  console.log(`Accuracy=${metrics.accuracy.toFixed(3)}, Precision=${metrics.precision.toFixed(3)}, Recall=${metrics.recall.toFixed(3)}, F1=${metrics.f1.toFixed(3)}`);
  console.log(`Report written to ${outPath}`);
}

main();
