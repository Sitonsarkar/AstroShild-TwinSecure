import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  Car,
  Cpu,
  Play,
  RefreshCw,
  Shield,
  ShieldAlert,
  Terminal,
  Zap,
} from "lucide-react";
import { motion } from "motion/react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { cn } from "./lib/utils";
import type {
  CANData,
  VehicleSensors,
  SecurityAssessment,
  TelemetryFrame,
  TrafficScenario,
  MitigationStatus,
} from "./types/security.ts";

type MonitorScenario = TrafficScenario | "random";

interface LogEntry {
  timestamp: number;
  message: string;
  tone: "ok" | "alert" | "info";
}

interface IncidentEntry {
  timestamp: number;
  attackType: string;
  mitigationStatus: MitigationStatus;
  action: string;
  preRisk: number;
  postRisk: number;
}

interface RiskTrendEntry {
  time: string;
  preRisk: number;
  postRisk: number;
}

const FALLBACK_SCENARIOS: TrafficScenario[] = ["normal", "dos", "spoofing", "fuzzing"];

export default function App() {
  const [telemetry, setTelemetry] = useState<TelemetryFrame | null>(null);
  const [history, setHistory] = useState<Array<{ time: string; speed: number }>>([]);
  const [assessment, setAssessment] = useState<SecurityAssessment | null>(null);
  const [isAssessing, setIsAssessing] = useState(false);
  const [isAutoPilot, setIsAutoPilot] = useState(false);
  const [logs, setLogs] = useState<LogEntry[]>([]);
  const [scenario, setScenario] = useState<MonitorScenario>("random");
  const [scenarioOptions, setScenarioOptions] = useState<TrafficScenario[]>(FALLBACK_SCENARIOS);
  const [incidentHistory, setIncidentHistory] = useState<IncidentEntry[]>([]);
  const [riskTrend, setRiskTrend] = useState<RiskTrendEntry[]>([]);

  const preFailures = useMemo(
    () => assessment?.formalVerification.properties.filter((property) => !property.satisfied).length ?? 0,
    [assessment],
  );
  const postFailures = useMemo(
    () => assessment?.postMitigationVerification.properties.filter((property) => !property.satisfied).length ?? 0,
    [assessment],
  );
  const attackDistribution = useMemo(() => {
    const buckets: Record<string, number> = {
      dos: 0,
      spoofing: 0,
      fuzzing: 0,
      anomaly: 0,
    };

    for (const incident of incidentHistory) {
      const key = incident.attackType.toLowerCase();
      if (buckets[key] !== undefined) {
        buckets[key] += 1;
      }
    }

    return Object.entries(buckets).map(([attack, count]) => ({ attack, count }));
  }, [incidentHistory]);

  const addLog = useCallback((message: string, tone: LogEntry["tone"]) => {
    setLogs((previous) => [{ timestamp: Date.now(), message, tone }, ...previous].slice(0, 16));
  }, []);

  const fetchTelemetry = useCallback(async () => {
    try {
      const params = scenario === "random" ? "" : `?scenario=${scenario}`;
      const response = await fetch(`/api/vehicle/telemetry${params}`);
      if (!response.ok) {
        throw new Error(`Telemetry request failed with status ${response.status}`);
      }
      const data = (await response.json()) as TelemetryFrame;
      setTelemetry(data);
      setHistory((previous) =>
        [...previous, { time: new Date(data.timestamp).toLocaleTimeString(), speed: data.sensors.speed }].slice(-30),
      );
      return data;
    } catch (error) {
      console.error("Failed to fetch telemetry", error);
      addLog("Telemetry fetch failed", "alert");
      return null;
    }
  }, [scenario, addLog]);

  const runAssessment = useCallback(
    async (canData: CANData, sensors: VehicleSensors) => {
      setIsAssessing(true);
      addLog(`Assessing frame 0x${canData.id_mf.toString(16).toUpperCase()}`, "info");

      try {
        const response = await fetch("/api/vehicle/assess", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ canBus: canData, sensors }),
        });
        if (!response.ok) {
          throw new Error(`Assessment request failed with status ${response.status}`);
        }

        const result = (await response.json()) as SecurityAssessment;
        setAssessment(result);
        setRiskTrend((previous) =>
          [
            ...previous,
            {
              time: new Date().toLocaleTimeString(),
              preRisk: Number((result.riskScore * 100).toFixed(1)),
              postRisk: Number((result.postMitigationRiskScore * 100).toFixed(1)),
            },
          ].slice(-16),
        );

        if (result.isAttack) {
          setIncidentHistory((previous) =>
            [
              {
                timestamp: Date.now(),
                attackType: result.attackType,
                mitigationStatus: result.mitigationStatus,
                action: result.runtimeAdaptiveResponse.actionLabel,
                preRisk: result.riskScore,
                postRisk: result.postMitigationRiskScore,
              },
              ...previous,
            ].slice(0, 10),
          );

          addLog(
            `[ALERT] ${result.attackType.toUpperCase()} -> ${result.runtimeAdaptiveResponse.actionLabel} (${result.mitigationStatus})`,
            "alert",
          );
          addLog(
            `Risk ${Math.round(result.riskScore * 100)}% -> ${Math.round(result.postMitigationRiskScore * 100)}%`,
            result.postMitigationRiskScore < result.riskScore ? "ok" : "alert",
          );
        } else {
          addLog(
            `[OK] benign traffic. Runtime policy: ${result.runtimeAdaptiveResponse.actionLabel}`,
            "ok",
          );
        }
      } catch (error) {
        console.error("Assessment failed", error);
        addLog("Assessment request failed", "alert");
      } finally {
        setIsAssessing(false);
      }
    },
    [addLog],
  );

  useEffect(() => {
    const loadScenarios = async () => {
      try {
        const response = await fetch("/api/vehicle/scenarios");
        const payload = (await response.json()) as { scenarios: TrafficScenario[] };
        if (Array.isArray(payload.scenarios) && payload.scenarios.length > 0) {
          setScenarioOptions(payload.scenarios);
        }
      } catch (error) {
        console.error("Failed to load scenarios", error);
      }
    };
    loadScenarios();
  }, []);

  useEffect(() => {
    fetchTelemetry();
  }, [fetchTelemetry]);

  useEffect(() => {
    if (!isAutoPilot) return undefined;

    const interval = setInterval(async () => {
      const current = await fetchTelemetry();
      if (!current) return;
      if (current.simulatedAttack || Math.random() > 0.55) {
        runAssessment(current.canBus, current.sensors);
      }
    }, 2800);

    return () => clearInterval(interval);
  }, [isAutoPilot, fetchTelemetry, runAssessment]);

  const shapChartData = assessment?.shapValues.slice(0, 6) ?? [];
  const riskLabel = assessment ? `${Math.round(assessment.riskScore * 100)}%` : "N/A";
  const attackBadge = assessment?.attackType ?? "None";
  const mitigationBadge = assessment?.mitigationStatus ?? "Idle";
  const overviewMetrics = [
    { label: "Risk", value: riskLabel, tone: "red" as const },
    { label: "Attack", value: attackBadge, tone: "amber" as const },
    { label: "Mitigation", value: mitigationBadge, tone: "sky" as const },
    { label: "Frames Assessed", value: `${riskTrend.length}`, tone: "emerald" as const },
  ];
  const attackPlaybook = [
    { name: "DoS Flood", vector: "High-rate ID & timing jitter" },
    { name: "Sensor Spoof", vector: "Forged speed/RPM state" },
    { name: "Payload Fuzzing", vector: "Randomized DLC/payload bytes" },
    { name: "Replay Drift", vector: "Stale frames with shifted timestamps" },
    { name: "Voltage Sag", vector: "Power anomaly to mask faults" },
    { name: "Thermal Runaway", vector: "Intake/Coolant temp spikes" },
  ];
  const modelPipeline = [
    { title: "Deep Detector", detail: "AURORA-GUARDIAN DNN + SHAP", tone: "emerald" as const },
    { title: "Rule Engine", detail: "CAN protocol & safety invariants", tone: "amber" as const },
    { title: "Ensemble", detail: "RF · XGBoost · LSTM voting", tone: "sky" as const },
    { title: "Adaptive RL", detail: "Runtime mitigation policy", tone: "pink" as const },
  ];
  const [showFormal, setShowFormal] = useState(true);
  const [showLogs, setShowLogs] = useState(true);
  return (
    <div className="min-h-screen bg-[#0A0A0B] text-zinc-100 font-sans selection:bg-emerald-500/25">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(circle_at_20%_20%,rgba(16,185,129,0.08),transparent_25%),radial-gradient(circle_at_80%_0,rgba(59,130,246,0.06),transparent_20%),radial-gradient(circle_at_50%_80%,rgba(244,63,94,0.05),transparent_20%)]" />

      <header className="sticky top-0 z-50 border-b border-white/5 bg-black/70 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/20 bg-emerald-500/10">
              <Shield className="h-6 w-6 text-emerald-500" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight">AstraShield TwinSecure</h1>
              <p className="text-[10px] font-medium uppercase tracking-widest text-zinc-500">
                AURORA-GUARDIAN Sensor Fusion Defense
              </p>
            </div>
          </div>

        </div>
      </header>

      <main className="mx-auto grid max-w-7xl grid-cols-1 gap-6 px-6 py-8 lg:grid-cols-12">
        <section className="lg:col-span-12">
          <div className="flex flex-col gap-3 rounded-2xl border border-white/10 bg-zinc-900/60 p-4 shadow-lg md:flex-row md:items-center md:justify-between">
            <div className="grid grid-cols-2 gap-2 md:flex md:flex-wrap md:gap-3">
              {overviewMetrics.map((metric) => (
                <OverviewCard key={metric.label} label={metric.label} value={metric.value} tone={metric.tone} />
              ))}
            </div>
            <div className="flex flex-wrap gap-3">
              <select
                value={scenario}
                onChange={(event) => setScenario(event.target.value as MonitorScenario)}
                className="rounded-lg border border-white/10 bg-zinc-900 px-3 py-2 text-xs uppercase tracking-wide text-zinc-300 focus:border-emerald-500/40 focus:outline-none"
              >
                <option value="random">random mix</option>
                {scenarioOptions.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
              <button
                onClick={() => setIsAutoPilot((prev) => !prev)}
                className={cn(
                  "flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition-all",
                  isAutoPilot
                    ? "bg-emerald-500 text-black shadow-[0_0_20px_rgba(16,185,129,0.3)]"
                    : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700",
                )}
              >
                {isAutoPilot ? <RefreshCw className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
                {isAutoPilot ? "Agent Active" : "Start Agent"}
              </button>
            </div>
          </div>
        </section>

        <section className="space-y-6 lg:col-span-8">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <StatusCard
              icon={<Zap className="h-5 w-5 text-yellow-500" />}
              label="Speed"
              value={`${telemetry?.sensors.speed.toFixed(1) || 0} km/h`}
              subValue="sensor stream"
            />
            <StatusCard
              icon={<Activity className="h-5 w-5 text-blue-500" />}
              label="Coolant"
              value={`${telemetry?.sensors.coolantTemp.toFixed(1) || 0} C`}
              subValue="thermal model"
            />
            <StatusCard
              icon={<Cpu className="h-5 w-5 text-purple-500" />}
              label="Engine RPM"
              value={`${Math.round(telemetry?.sensors.engineRpm || 0)}`}
              subValue={`attack ${assessment?.attackType || "none"}`}
            />
            <StatusCard
              icon={<ShieldAlert className="h-5 w-5 text-emerald-500" />}
              label="Risk Delta"
              value={
                assessment
                  ? `${Math.round(assessment.riskScore * 100)} -> ${Math.round(assessment.postMitigationRiskScore * 100)}%`
                  : "--"
              }
              subValue={assessment?.mitigationStatus || "not assessed"}
            />
          </div>

          {telemetry && (
            <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
              <div className="mb-4 flex items-center justify-between">
                <h3 className="text-sm font-medium">Sensor Fusion Suite (10 Sensors)</h3>
                <span className="text-[10px] uppercase tracking-widest text-zinc-500">live</span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px] md:grid-cols-5">
                <SensorTile label="Speed" value={`${telemetry.sensors.speed.toFixed(1)} km/h`} tone="emerald" />
                <SensorTile label="Coolant" value={`${telemetry.sensors.coolantTemp.toFixed(1)} C`} tone="amber" />
                <SensorTile label="Engine RPM" value={`${Math.round(telemetry.sensors.engineRpm)} rpm`} tone="sky" />
                <SensorTile label="Throttle" value={`${telemetry.sensors.throttlePosition.toFixed(1)} %`} tone="emerald" />
                <SensorTile label="Brake" value={`${telemetry.sensors.brakePressure.toFixed(1)} %`} tone="pink" />
                <SensorTile label="Steering" value={`${telemetry.sensors.steeringAngle.toFixed(1)} deg`} tone="sky" />
                <SensorTile label="Voltage" value={`${telemetry.sensors.batteryVoltage.toFixed(2)} V`} tone="amber" />
                <SensorTile label="Fuel" value={`${telemetry.sensors.fuelLevel.toFixed(1)} %`} tone="emerald" />
                <SensorTile label="Yaw Rate" value={`${telemetry.sensors.yawRate.toFixed(2)} deg/s`} tone="pink" />
                <SensorTile label="Intake Air" value={`${telemetry.sensors.intakeAirTemp.toFixed(1)} C`} tone="amber" />
              </div>
            </div>
          )}

          <div className="relative overflow-hidden rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/5 to-transparent opacity-60" />
            <div className="relative z-10 flex h-[370px] flex-col">
              <div className="mb-5 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Car className="h-5 w-5 text-zinc-400" />
                  <h2 className="font-medium">Digital Twin Runtime</h2>
                </div>
                <div className="rounded-full border border-emerald-500/20 bg-emerald-500/10 px-3 py-1 text-[10px] font-bold uppercase tracking-wider text-emerald-500">
                  runtime adaptive
                </div>
              </div>

              <div className="flex flex-1 items-center justify-center">
                <motion.div
                  animate={{ y: [0, -8, 0] }}
                  transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}
                  className="relative"
                >
                  <Car className="h-44 w-44 text-zinc-700 opacity-50" />
                  <div className="absolute inset-0 flex items-center justify-center">
                    <div className="h-56 w-56 rounded-full border border-emerald-500/20 animate-[ping_3s_infinite]" />
                  </div>
                </motion.div>
              </div>

              <div className="h-28">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                    <XAxis dataKey="time" hide />
                    <YAxis hide domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#18181B",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: "8px",
                      }}
                    />
                    <Line type="monotone" dataKey="speed" stroke="#10B981" strokeWidth={2} dot={false} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-5">
              <h3 className="mb-3 text-sm font-medium">Attack Risk Trend</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={riskTrend}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                    <XAxis dataKey="time" tick={{ fontSize: 10, fill: "#71717A" }} />
                    <YAxis tick={{ fontSize: 10, fill: "#71717A" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#18181B",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: "8px",
                      }}
                    />
                    <Line type="monotone" dataKey="preRisk" stroke="#EF4444" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="postRisk" stroke="#10B981" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-5">
              <h3 className="mb-3 text-sm font-medium">Attack Type Distribution</h3>
              <div className="h-60">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={attackDistribution}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#ffffff08" vertical={false} />
                    <XAxis dataKey="attack" tick={{ fontSize: 10, fill: "#71717A" }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 10, fill: "#71717A" }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#18181B",
                        border: "1px solid rgba(255,255,255,0.12)",
                        borderRadius: "8px",
                      }}
                    />
                    <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                      {attackDistribution.map((entry, index) => (
                        <Cell key={`${entry.attack}-${index}`} fill="#F97316" />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="overflow-hidden rounded-2xl border border-white/5 bg-zinc-900/50">
            <div className="flex items-center justify-between border-b border-white/5 px-6 py-4">
              <div className="flex items-center gap-2">
                <Terminal className="h-4 w-4 text-zinc-500" />
                <h3 className="text-sm font-medium">Raw CAN Bus Traffic</h3>
              </div>
              <button onClick={fetchTelemetry} className="text-xs text-zinc-400 transition-colors hover:text-white">
                Refresh Data
              </button>
            </div>
            <div className="overflow-x-auto p-4">
              <table className="w-full text-left font-mono text-xs">
                <thead>
                  <tr className="border-b border-white/5 text-zinc-500">
                    <th className="pb-3 font-medium">ID_MF</th>
                    <th className="pb-3 font-medium">DLC</th>
                    <th className="pb-3 font-medium">PAYLOAD</th>
                    <th className="pb-3 font-medium">TD_TS_MF</th>
                    <th className="pb-3 font-medium">TD_ID_MF</th>
                    <th className="pb-3 font-medium">ACTION</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/5">
                  {telemetry && (
                    <tr>
                      <td className="py-3 text-emerald-500">0x{telemetry.canBus.id_mf.toString(16).toUpperCase()}</td>
                      <td className="py-3 text-zinc-300">{telemetry.canBus.dlc}</td>
                      <td className="py-3 text-zinc-300">
                        {telemetry.canBus.payload.map((byte) => byte.toString(16).padStart(2, "0")).join(" ")}
                      </td>
                      <td className="py-3 text-zinc-500">{telemetry.canBus.td_ts_mf.toFixed(5)}</td>
                      <td className="py-3 text-zinc-500">{telemetry.canBus.td_id_mf.toFixed(5)}</td>
                      <td className="py-3">
                        <button
                          onClick={() => runAssessment(telemetry.canBus, telemetry.sensors)}
                          disabled={isAssessing}
                          className="rounded bg-zinc-800 px-3 py-1 text-[10px] font-bold uppercase tracking-wider transition-colors hover:bg-zinc-700 disabled:opacity-50"
                        >
                          {isAssessing ? "Analyzing..." : "Assess + Mitigate"}
                        </button>
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

        </section>

        <section className="space-y-6 lg:col-span-4">
          <div className="rounded-2xl border border-white/5 bg-zinc-900/60 p-6">
            <h3 className="mb-3 text-sm font-medium">Model Pathway</h3>
            <div className="grid grid-cols-1 gap-2">
              {modelPipeline.map((item) => (
                <PipelineCard key={item.title} title={item.title} detail={item.detail} tone={item.tone} />
              ))}
            </div>
          </div>

          <div
            className={cn(
              "rounded-2xl border p-6 transition-all duration-500",
              assessment?.isAttack ? "border-red-500/25 bg-red-500/10" : "border-white/5 bg-zinc-900/50",
            )}
          >
            <div className="mb-5 flex items-center justify-between">
              <h3 className="flex items-center gap-2 font-medium">
                <ShieldAlert className={cn("h-5 w-5", assessment?.isAttack ? "text-red-500" : "text-emerald-500")} />
                AURORA-GUARDIAN Detection
              </h3>
              {assessment && (
                <span
                  className={cn(
                    "rounded-full px-2 py-1 text-[10px] font-bold uppercase tracking-wider",
                    assessment.isAttack ? "bg-red-500 text-white" : "bg-emerald-500 text-black",
                  )}
                >
                  {assessment.isAttack ? "attack" : "secure"}
                </span>
              )}
            </div>

            {assessment ? (
              <div className="space-y-4">
                <p className="text-xs italic leading-relaxed text-zinc-400">"{assessment.explanation}"</p>
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px] text-zinc-500">
                    <span>detected risk {(assessment.riskScore * 100).toFixed(1)}%</span>
                    <span>confidence {(assessment.confidence * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-1 overflow-hidden rounded-full bg-zinc-800">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${assessment.riskScore * 100}%` }}
                      className="h-full bg-red-500"
                    />
                  </div>
                </div>
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-[11px] text-zinc-500">
                    <span>post-mitigation {(assessment.postMitigationRiskScore * 100).toFixed(1)}%</span>
                    <span>{assessment.mitigationStatus}</span>
                  </div>
                  <div className="h-1 overflow-hidden rounded-full bg-zinc-800">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${assessment.postMitigationRiskScore * 100}%` }}
                      className={cn(
                        "h-full",
                        assessment.mitigationStatus === "resolved" && "bg-emerald-500",
                        assessment.mitigationStatus === "stabilizing" && "bg-amber-500",
                        assessment.mitigationStatus === "monitoring" && "bg-sky-500",
                        assessment.mitigationStatus === "escalated" && "bg-red-500",
                      )}
                    />
                  </div>
                </div>
                <div className="rounded-lg border border-white/5 bg-black/20 p-3 text-[11px] text-zinc-400">
                  <p>
                    <span className="text-zinc-500">detector:</span> {assessment.detector} ({assessment.modelVersion})
                  </p>
                  <p>
                    <span className="text-zinc-500">attack type:</span> {assessment.attackType}
                  </p>
                  <p>
                    <span className="text-zinc-500">rule hits:</span> {assessment.ruleHits.join(", ") || "none"}
                  </p>
                </div>
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center py-10 text-zinc-600">
                <BarChart3 className="mb-3 h-12 w-12 opacity-20" />
                <p className="text-xs">Awaiting data assessment...</p>
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-medium">Runtime Adaptive Response</h3>
              {assessment && (
                <span
                  className={cn(
                    "rounded-full px-2 py-1 text-[10px] font-bold uppercase tracking-wider",
                    assessment.mitigationStatus === "resolved" && "bg-emerald-500 text-black",
                    assessment.mitigationStatus === "stabilizing" && "bg-amber-500 text-black",
                    assessment.mitigationStatus === "monitoring" && "bg-sky-500 text-black",
                    assessment.mitigationStatus === "escalated" && "bg-red-500 text-white",
                  )}
                >
                  {assessment.mitigationStatus}
                </span>
              )}
            </div>
            {assessment ? (
              <div className="space-y-3 text-xs">
                <p className="text-zinc-300">
                  <span className="text-zinc-500">Action:</span> {assessment.runtimeAdaptiveResponse.actionLabel}
                </p>
                <p className="leading-relaxed text-zinc-400">{assessment.runtimeAdaptiveResponse.rationale}</p>
                <div className="grid grid-cols-3 gap-2 text-[10px]">
                  <MetricTile label="Effectiveness" value={`${Math.round(assessment.runtimeAdaptiveResponse.effectiveness * 100)}%`} />
                  <MetricTile label="Reward" value={assessment.runtimeAdaptiveResponse.reward.toFixed(3)} />
                  <MetricTile label="Q-Value" value={assessment.runtimeAdaptiveResponse.qValue.toFixed(3)} />
                </div>
                <div className="rounded-lg border border-white/5 bg-black/20 p-3">
                  <p className="mb-2 text-[10px] uppercase tracking-widest text-zinc-500">Multi-Attack Queue</p>
                  {assessment.runtimeAdaptiveResponse.attackQueue.length === 0 ? (
                    <p className="text-[11px] text-zinc-500">No active attack queue.</p>
                  ) : (
                    <div className="space-y-1">
                      {assessment.runtimeAdaptiveResponse.attackQueue.map((entry) => (
                        <p key={`${entry.attackType}-${entry.lastSeen}`} className="text-[11px] text-zinc-300">
                          {entry.attackType}: active {entry.activeCount}, total {entry.totalDetected}
                        </p>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ) : (
              <p className="text-xs text-zinc-600">Assessment will trigger adaptive mitigation policy.</p>
            )}
          </div>

          <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="text-sm font-medium">Formal Verification (Before / After)</h3>
              <button
                onClick={() => setShowFormal((prev) => !prev)}
                className="text-[11px] text-zinc-400 hover:text-white"
              >
                {showFormal ? "Collapse" : "Expand"}
              </button>
            </div>
            {assessment ? (
              <div className="space-y-3">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span>failed props {preFailures} → {postFailures}</span>
                  <span>{assessment.postMitigationVerification.verdict}</span>
                </div>
                {showFormal && (
                  <div className="space-y-2">
                    {assessment.postMitigationVerification.properties.map((property) => (
                      <div key={property.id} className="rounded-lg border border-white/5 bg-black/20 p-3">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="font-mono text-zinc-400">{property.formula}</span>
                          <span className={property.satisfied ? "text-emerald-400" : "text-red-400"}>
                            {property.satisfied ? "PASS" : "FAIL"}
                          </span>
                        </div>
                        <p className="mt-1 text-[10px] leading-relaxed text-zinc-500">{property.description}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <p className="text-xs text-zinc-600">Run an assessment to execute model checking.</p>
            )}
          </div>

          <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <h3 className="mb-4 text-sm font-medium">XAI: Sensor-Fusion SHAP Approximation</h3>
            <div className="h-44">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={shapChartData} layout="vertical" margin={{ left: -15 }}>
                  <XAxis type="number" hide />
                  <YAxis dataKey="feature" type="category" width={100} tick={{ fontSize: 10, fill: "#71717A" }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#18181B",
                      border: "1px solid rgba(255,255,255,0.12)",
                      borderRadius: "8px",
                    }}
                  />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {shapChartData.map((entry, index) => (
                      <Cell key={`${entry.feature}-${index}`} fill={entry.value > 0 ? "#10B981" : "#EF4444"} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <div className="mb-4 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-medium">
                <Terminal className="h-4 w-4 text-zinc-500" />
                Event Logs
              </h3>
              <button
                onClick={() => setShowLogs((prev) => !prev)}
                className="text-[11px] text-zinc-400 hover:text-white"
              >
                {showLogs ? "Collapse" : "Expand"}
              </button>
            </div>
            {showLogs && (
              <div className="space-y-2 max-h-56 overflow-auto pr-2">
                {logs.map((entry) => (
                  <div key={`${entry.timestamp}-${entry.message}`} className="flex gap-3 font-mono text-[10px]">
                    <span className="text-zinc-600">[{new Date(entry.timestamp).toLocaleTimeString()}]</span>
                    <span
                      className={cn(
                        entry.tone === "alert" && "text-red-400",
                        entry.tone === "ok" && "text-emerald-400",
                        entry.tone === "info" && "text-zinc-300",
                      )}
                    >
                      {entry.message}
                    </span>
                  </div>
                ))}
                {logs.length === 0 && <p className="text-[10px] italic text-zinc-600">No events recorded yet.</p>}
              </div>
            )}
          </div>

          <div className="rounded-2xl border border-emerald-500/10 bg-emerald-500/5 p-6">
            <h3 className="mb-2 flex items-center gap-2 text-sm font-medium text-emerald-500">
              <AlertTriangle className="h-4 w-4" />
              Multi-Attack Response History
            </h3>
            {incidentHistory.length === 0 ? (
              <p className="text-xs text-zinc-500">No attack incidents mitigated yet.</p>
            ) : (
              <div className="space-y-2">
                {incidentHistory.map((incident) => (
                  <div key={`${incident.timestamp}-${incident.attackType}`} className="rounded-lg border border-white/5 bg-black/20 p-2 text-[11px]">
                    <p className="text-zinc-300">
                      {incident.attackType} | {incident.action}
                    </p>
                    <p className="text-zinc-500">
                      {Math.round(incident.preRisk * 100)}% {"->"} {Math.round(incident.postRisk * 100)}% | {incident.mitigationStatus}
                    </p>
                  </div>
                ))}
              </div>
            )}
            {assessment && (
              <p className="mt-3 text-[10px] text-zinc-500">
                dataset samples: {assessment.datasetStats.sampleCount} | attack ratio:{" "}
                {(assessment.datasetStats.attackRatio * 100).toFixed(1)}% | validation accuracy:{" "}
                {(assessment.datasetStats.validationAccuracy * 100).toFixed(1)}% | epochs:{" "}
                {assessment.datasetStats.deepLearningEpochs}
              </p>
            )}
          </div>

          <div className="rounded-2xl border border-white/5 bg-zinc-900/50 p-6">
            <h3 className="mb-3 text-sm font-medium">Attack Playbook (what we test)</h3>
            <div className="space-y-2 text-[11px]">
              {attackPlaybook.map((attack) => (
                <div key={attack.name} className="rounded-lg border border-white/5 bg-black/20 p-2">
                  <p className="text-zinc-200 font-medium">{attack.name}</p>
                  <p className="text-zinc-500">{attack.vector}</p>
                </div>
              ))}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

function OverviewCard({ label, value, tone }: { label: string; value: string; tone: "red" | "amber" | "sky" | "emerald" }) {
  const toneMap: Record<string, string> = {
    red: "border-red-500/30 bg-red-500/10 text-red-100",
    amber: "border-amber-500/30 bg-amber-500/10 text-amber-100",
    sky: "border-sky-500/30 bg-sky-500/10 text-sky-100",
    emerald: "border-emerald-500/30 bg-emerald-500/10 text-emerald-100",
  };
  return (
    <div className={cn("rounded-2xl border p-4 shadow-sm backdrop-blur-sm", toneMap[tone])}>
      <p className="text-[10px] uppercase tracking-widest text-white/80">{label}</p>
      <p className="text-xl font-semibold">{value}</p>
    </div>
  );
}

function StatusCard({
  icon,
  label,
  value,
  subValue,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  subValue: string;
}) {
  return (
    <div className="group rounded-2xl border border-white/5 bg-zinc-900/50 p-5 transition-colors hover:border-white/10">
      <div className="mb-3 flex items-center gap-3">
        <div className="rounded-lg bg-white/5 p-2 transition-transform group-hover:scale-110">{icon}</div>
        <span className="text-xs font-medium text-zinc-500">{label}</span>
      </div>
      <div className="space-y-1">
        <div className="text-2xl font-semibold tracking-tight">{value}</div>
        <div className="text-[10px] font-medium uppercase tracking-wider text-zinc-600">{subValue}</div>
      </div>
    </div>
  );
}

function SensorTile({ label, value, tone }: { label: string; value: string; tone: "emerald" | "amber" | "sky" | "pink" }) {
  const toneMap: Record<string, string> = {
    emerald: "border-emerald-500/25 bg-emerald-500/5",
    amber: "border-amber-500/25 bg-amber-500/5",
    sky: "border-sky-500/25 bg-sky-500/5",
    pink: "border-pink-500/25 bg-pink-500/5",
  };
  return (
    <div className={cn("rounded-md border p-2 shadow-inner", toneMap[tone])}>
      <div className="flex items-center justify-between">
        <p className="text-[9px] uppercase tracking-widest text-white/70">{label}</p>
        <span className="h-2 w-2 rounded-full bg-white/40" />
      </div>
      <p className="font-mono text-[11px] text-zinc-50">{value}</p>
    </div>
  );
}

function MetricTile({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-white/5 bg-zinc-900/70 p-2">
      <p className="text-[9px] uppercase tracking-widest text-zinc-500">{label}</p>
      <p className="font-mono text-[11px] text-zinc-200">{value}</p>
    </div>
  );
}

function PipelineCard({ title, detail, tone }: { title: string; detail: string; tone: "emerald" | "amber" | "sky" | "pink" }) {
  const toneMap: Record<string, string> = {
    emerald: "border-emerald-500/30 bg-emerald-500/5 text-emerald-100",
    amber: "border-amber-500/30 bg-amber-500/5 text-amber-100",
    sky: "border-sky-500/30 bg-sky-500/5 text-sky-100",
    pink: "border-pink-500/30 bg-pink-500/5 text-pink-100",
  };
  return (
    <div className={cn("rounded-xl border p-3", toneMap[tone])}>
      <p className="text-[11px] font-semibold">{title}</p>
      <p className="text-[11px] text-white/80">{detail}</p>
    </div>
  );
}
