import React from "react";

export type SwarmWorkerStatus = "queued" | "running" | "completed" | "failed" | "timeout";

export interface SwarmWorkerState {
  task_id: string;
  companion_id: string;
  role_id: string;
  status: SwarmWorkerStatus;
  detail: string;
}

export interface SwarmProgressEventPayload {
  event_type?: string;
  swarm_id?: string | null;
  task_id?: string | null;
  companion_id?: string | null;
  role_id?: string | null;
  status?: string | null;
  detail?: string | null;
  timestamp_ms?: number | null;
}

export interface SwarmProgressState {
  swarmId: string | null;
  active: boolean;
  dismissed: boolean;
  workers: Record<string, SwarmWorkerState>;
  succeeded: number;
  failed: number;
  status: "idle" | "running" | "completed" | "partial" | "failed";
}

export const MAX_TRACKED_WORKERS = 16;

const hasOwn = (obj: object, key: string): boolean =>
  Object.prototype.hasOwnProperty.call(obj, key);

export const INITIAL_SWARM_STATE: SwarmProgressState = {
  swarmId: null,
  active: false,
  dismissed: false,
  workers: {},
  succeeded: 0,
  failed: 0,
  status: "idle",
};

export function dismissSwarmState(): SwarmProgressState {
  return {
    ...INITIAL_SWARM_STATE,
    dismissed: true,
    workers: {},
  };
}

function recountWorkers(workers: Record<string, SwarmWorkerState>): { succeeded: number; failed: number } {
  let succeeded = 0;
  let failed = 0;
  for (const w of Object.values(workers)) {
    if (w.status === "completed") succeeded += 1;
    else if (w.status === "failed" || w.status === "timeout") failed += 1;
  }
  return { succeeded, failed };
}

function upsertWorker(
  workers: Record<string, SwarmWorkerState>,
  event: SwarmProgressEventPayload,
  status: SwarmWorkerStatus,
): Record<string, SwarmWorkerState> {
  const taskId = String(event.task_id || "").trim();
  if (!taskId) return workers;
  if (!hasOwn(workers, taskId) && Object.keys(workers).length >= MAX_TRACKED_WORKERS) {
    return workers;
  }
  const prev = hasOwn(workers, taskId) ? workers[taskId] : undefined;
  return {
    ...workers,
    [taskId]: {
      task_id: taskId,
      companion_id: String(event.companion_id || prev?.companion_id || "satura").toLowerCase(),
      role_id: String(event.role_id || prev?.role_id || "companion").toLowerCase(),
      status,
      detail: String(event.detail || prev?.detail || ""),
    },
  };
}

export function applySwarmProgressEvent(
  state: SwarmProgressState,
  event: SwarmProgressEventPayload | null | undefined,
): SwarmProgressState {
  if (!event || typeof event.event_type !== "string") return state;
  const evType = event.event_type;
  const swarmId = typeof event.swarm_id === "string" && event.swarm_id.trim() ? event.swarm_id.trim() : null;

  if (evType === "swarm_started") {
    return {
      swarmId: swarmId || "swarm",
      active: true,
      dismissed: false,
      workers: {},
      succeeded: 0,
      failed: 0,
      status: "running",
    };
  }

  if (state.swarmId && swarmId && state.swarmId !== swarmId) {
    return state;
  }

  const workerStatusMap: Record<string, SwarmWorkerStatus> = {
    worker_started: "running",
    worker_completed: "completed",
    worker_failed: "failed",
    worker_timeout: "timeout",
  };

  if (hasOwn(workerStatusMap, evType)) {
    const nextWorkers = upsertWorker(state.workers, event, workerStatusMap[evType]);
    const counts = recountWorkers(nextWorkers);
    return {
      ...state,
      swarmId: state.swarmId || swarmId || "swarm",
      active: state.status === "idle" ? true : state.active,
      dismissed: false,
      workers: nextWorkers,
      succeeded: counts.succeeded,
      failed: counts.failed,
      status: state.active || state.status === "idle" ? "running" : state.status,
    };
  }

  if (evType === "swarm_completed") {
    const counts = recountWorkers(state.workers);
    const derivedStatus: SwarmProgressState["status"] =
      counts.failed === 0 ? "completed" : counts.succeeded > 0 ? "partial" : "failed";
    const payloadStatus = event.status;
    const finalStatus: SwarmProgressState["status"] =
      payloadStatus === "completed" || payloadStatus === "partial" || payloadStatus === "failed"
        ? payloadStatus
        : derivedStatus;
    return {
      ...state,
      swarmId: state.swarmId || swarmId || "swarm",
      active: false,
      dismissed: false,
      succeeded: counts.succeeded,
      failed: counts.failed,
      status: finalStatus,
    };
  }

  return state;
}

const COMPANION_META: Record<string, { label: string; color: string }> = {
  satura: { label: "Satura", color: "#38bdf8" },
  thena: { label: "Thena", color: "#a78bfa" },
  luna: { label: "Luna", color: "#34d399" },
  orbita: { label: "Orbita", color: "#fbbf24" },
};

const STATUS_STYLE: Record<SwarmWorkerStatus, { label: string; color: string; bg: string }> = {
  queued: { label: "queued", color: "#94a3b8", bg: "rgba(148, 163, 184, 0.14)" },
  running: { label: "running", color: "#38bdf8", bg: "rgba(56, 189, 248, 0.16)" },
  completed: { label: "done", color: "#34d399", bg: "rgba(52, 211, 153, 0.16)" },
  failed: { label: "failed", color: "#f87171", bg: "rgba(248, 113, 113, 0.16)" },
  timeout: { label: "timeout", color: "#fbbf24", bg: "rgba(251, 191, 36, 0.16)" },
};

export interface SwarmProgressStripProps {
  state: SwarmProgressState;
  onDismiss: () => void;
}

export const SwarmProgressStrip: React.FC<SwarmProgressStripProps> = ({ state, onDismiss }) => {
  const workers = Object.values(state.workers);
  if (state.dismissed || (!state.active && !state.swarmId && workers.length === 0)) {
    return null;
  }

  return (
    <div
      role="status"
      aria-live="polite"
      style={{
        flexShrink: 0,
        margin: "10px 24px 8px",
        padding: "8px 12px",
        borderRadius: "10px",
        background: "rgba(8, 14, 24, 0.88)",
        border: "1px solid var(--border-subtle)",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        gap: "12px",
        flexWrap: "wrap",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: "8px", flexWrap: "wrap", minWidth: 0 }}>
        <span
          style={{
            fontSize: "11px",
            fontWeight: 700,
            letterSpacing: "0.08em",
            textTransform: "uppercase",
            color: state.active ? "#38bdf8" : state.failed > 0 ? "#fbbf24" : "#34d399",
            paddingRight: "4px",
          }}
        >
          {state.active ? "Swarm Live" : "Swarm Done"}
        </span>

        {workers.map((w) => {
          const meta = hasOwn(COMPANION_META, w.companion_id)
            ? COMPANION_META[w.companion_id]
            : {
                label: w.companion_id.charAt(0).toUpperCase() + w.companion_id.slice(1),
                color: "#94a3b8",
              };
          const st = hasOwn(STATUS_STYLE, w.status)
            ? STATUS_STYLE[w.status]
            : STATUS_STYLE.queued;
          return (
            <div
              key={w.task_id}
              title={w.detail || `${meta.label} · ${w.role_id}`}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "6px",
                padding: "3px 8px",
                borderRadius: "999px",
                background: "rgba(255, 255, 255, 0.04)",
                border: "1px solid rgba(255, 255, 255, 0.08)",
                fontSize: "12px",
                color: "var(--text-primary)",
              }}
            >
              <span
                style={{
                  width: 7,
                  height: 7,
                  borderRadius: "50%",
                  background: meta.color,
                  boxShadow: w.status === "running" ? `0 0 8px ${meta.color}` : "none",
                }}
              />
              <span style={{ fontWeight: 600 }}>{meta.label}</span>
              <span style={{ color: "var(--text-muted)", fontSize: "11px" }}>{w.role_id}</span>
              <span
                style={{
                  fontSize: "10px",
                  fontWeight: 700,
                  textTransform: "uppercase",
                  color: st.color,
                  background: st.bg,
                  padding: "1px 5px",
                  borderRadius: "4px",
                }}
              >
                {st.label}
              </span>
            </div>
          );
        })}

        {workers.length === 0 && (
          <span style={{ fontSize: "12px", color: "var(--text-muted)" }}>Initializing workers...</span>
        )}
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "10px", flexShrink: 0 }}>
        <span style={{ fontSize: "11px", color: "var(--text-secondary)" }}>
          {state.succeeded} ok{state.failed > 0 ? ` · ${state.failed} err` : ""}
        </span>
        {!state.active && (
          <button
            type="button"
            aria-label="Dismiss swarm progress"
            onClick={onDismiss}
            style={{
              background: "transparent",
              border: "1px solid var(--border-subtle)",
              color: "var(--text-secondary)",
              borderRadius: "6px",
              width: 22,
              height: 22,
              lineHeight: "18px",
              fontSize: "14px",
              cursor: "pointer",
            }}
          >
            ×
          </button>
        )}
      </div>
    </div>
  );
};
