import "dotenv/config";
import express from "express";
import { createServer as createViteServer } from "vite";
import path from "path";
import { fileURLToPath } from "url";
import type { BaseSecurityAssessment, CANData, SecurityAssessment, VehicleSensors } from "./src/types/security.ts";
import { AVAILABLE_SCENARIOS, generateTelemetryFrame, parseScenario } from "./src/services/canDataset.ts";
import { assessDeepSecurity } from "./src/services/detectionEngine.ts";
import { runProbabilisticModelCheck } from "./src/services/modelChecker.ts";
import { applyRuntimeAdaptiveResponse } from "./src/services/adaptiveResponseEngine.ts";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}

function isValidCANData(input: unknown): input is CANData {
  if (!input || typeof input !== "object") return false;
  const candidate = input as Partial<CANData>;

  return (
    typeof candidate.id_mf === "number" &&
    Number.isFinite(candidate.id_mf) &&
    typeof candidate.dlc === "number" &&
    Number.isFinite(candidate.dlc) &&
    Array.isArray(candidate.payload) &&
    candidate.payload.every((value) => typeof value === "number" && Number.isFinite(value)) &&
    typeof candidate.td_ts_mf === "number" &&
    Number.isFinite(candidate.td_ts_mf) &&
    typeof candidate.td_id_mf === "number" &&
    Number.isFinite(candidate.td_id_mf)
  );
}

function isValidSensors(input: unknown): input is VehicleSensors {
  if (!input || typeof input !== "object") return false;
  const sensors = input as Partial<VehicleSensors>;

  const keys: (keyof VehicleSensors)[] = [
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
  ];

  return keys.every((key) => typeof sensors[key] === "number" && Number.isFinite(sensors[key] as number));
}

function normalizeCanData(canData: CANData): CANData {
  const payload = Array.from({ length: 8 }, (_, index) => canData.payload[index] ?? 0).map((value) =>
    clamp(Math.round(value), 0, 255),
  );

  return {
    id_mf: Math.round(clamp(canData.id_mf, 0, 2047)),
    dlc: Math.round(clamp(canData.dlc, 0, 8)),
    payload,
    td_ts_mf: clamp(canData.td_ts_mf, 0, 0.5),
    td_id_mf: clamp(canData.td_id_mf, 0, 1),
  };
}

function normalizeSensors(sensors: VehicleSensors): VehicleSensors {
  return {
    speed: clamp(sensors.speed, 0, 220),
    coolantTemp: clamp(sensors.coolantTemp, 40, 140),
    engineRpm: clamp(sensors.engineRpm, 0, 9000),
    throttlePosition: clamp(sensors.throttlePosition, 0, 100),
    brakePressure: clamp(sensors.brakePressure, 0, 100),
    steeringAngle: clamp(sensors.steeringAngle, -90, 90),
    batteryVoltage: clamp(sensors.batteryVoltage, 9, 16),
    fuelLevel: clamp(sensors.fuelLevel, 0, 100),
    yawRate: clamp(sensors.yawRate, -12, 12),
    intakeAirTemp: clamp(sensors.intakeAirTemp, -10, 80),
  };
}

function parseAssessmentInput(input: unknown) {
  if (isValidCANData(input)) {
    return {
      canData: normalizeCanData(input),
      sensors: undefined,
    };
  }

  if (input && typeof input === "object") {
    const candidate = input as { canBus?: unknown; sensors?: unknown };
    if (isValidCANData(candidate.canBus)) {
      return {
        canData: normalizeCanData(candidate.canBus),
        sensors: isValidSensors(candidate.sensors) ? normalizeSensors(candidate.sensors) : undefined,
      };
    }
  }

  return null;
}

async function startServer() {
  const app = express();
  const PORT = Number(process.env.PORT || 3000);

  app.use(express.json({ limit: "1mb" }));

  app.get("/api/health", (_req, res) => {
    res.json({
      status: "ok",
      project: "AstraShield TwinSecure",
      approach: "AURORA-GUARDIAN Sensor Fusion Defense",
      detector: "deep-learning online",
      formalVerification: "online",
      adaptiveResponse: "reinforcement-learning online",
    });
  });

  app.get("/api/vehicle/scenarios", (_req, res) => {
    res.json({ scenarios: AVAILABLE_SCENARIOS });
  });

  app.get("/api/vehicle/telemetry", (req, res) => {
    const scenarioParam = typeof req.query.scenario === "string" ? req.query.scenario : undefined;
    const telemetry = generateTelemetryFrame(parseScenario(scenarioParam));
    res.json(telemetry);
  });

  app.post("/api/vehicle/assess", async (req, res) => {
    try {
      const parsed = parseAssessmentInput(req.body);
      if (!parsed) {
        res.status(400).json({ error: "Invalid CAN payload." });
        return;
      }

      const { canData, sensors } = parsed;
      const baseAssessment = assessDeepSecurity(canData, sensors);
      const formalVerification = runProbabilisticModelCheck(baseAssessment);
      const runtimeAdaptiveResponse = applyRuntimeAdaptiveResponse(baseAssessment, formalVerification);

      const postMitigationIsAttack =
        runtimeAdaptiveResponse.status === "resolved" ? false : runtimeAdaptiveResponse.residualRiskScore >= 0.52;
      const postMitigationAttackType = postMitigationIsAttack ? baseAssessment.attackType : "normal";
      const postMitigationConfidence = postMitigationIsAttack
        ? runtimeAdaptiveResponse.residualRiskScore
        : 1 - runtimeAdaptiveResponse.residualRiskScore;

      const postMitigationAssessment: BaseSecurityAssessment = {
        ...baseAssessment,
        isAttack: postMitigationIsAttack,
        attackType: postMitigationAttackType,
        riskScore: runtimeAdaptiveResponse.residualRiskScore,
        riskLevel: runtimeAdaptiveResponse.residualRiskLevel,
        confidence: Number(postMitigationConfidence.toFixed(3)),
        explanation: `${baseAssessment.explanation} Adaptive response: ${runtimeAdaptiveResponse.actionLabel} -> ${runtimeAdaptiveResponse.status}.`,
      };

      const postMitigationVerification = runProbabilisticModelCheck(postMitigationAssessment);

      const assessment: SecurityAssessment = {
        ...baseAssessment,
        postMitigationRiskScore: runtimeAdaptiveResponse.residualRiskScore,
        postMitigationRiskLevel: runtimeAdaptiveResponse.residualRiskLevel,
        mitigationStatus: runtimeAdaptiveResponse.status,
        runtimeAdaptiveResponse,
        formalVerification,
        postMitigationVerification,
      };

      res.json(assessment);
    } catch (error) {
      console.error("Assessment failed", error);
      res.status(500).json({ error: "Assessment failed" });
    }
  });

  app.post("/api/vehicle/formal-verify", (req, res) => {
    const parsed = parseAssessmentInput(req.body);
    if (!parsed) {
      res.status(400).json({ error: "Invalid CAN payload." });
      return;
    }

    const baseAssessment = assessDeepSecurity(parsed.canData, parsed.sensors);
    const formalVerification = runProbabilisticModelCheck(baseAssessment);
    res.json({
      riskScore: baseAssessment.riskScore,
      isAttack: baseAssessment.isAttack,
      formalVerification,
    });
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, "dist")));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(__dirname, "dist/index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
