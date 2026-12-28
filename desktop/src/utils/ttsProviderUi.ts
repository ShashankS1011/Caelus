/**
 * Pure UI helpers for pluggable TTS provider controls in SettingsPage.
 * Zero React/Tauri imports so it can be unit-tested directly under `node --test`.
 */

export type TtsProviderId = "builtin" | "piper" | "cosyvoice";

export interface TtsProviderInfo {
  name: string;
  available: boolean;
}

export const TTS_PROVIDER_IDS: readonly TtsProviderId[] = [
  "builtin",
  "piper",
  "cosyvoice",
];

const BASE_PROVIDER_LABELS: Record<TtsProviderId, string> = {
  builtin: "Built-in (Kokoro / SAPI5)",
  piper: "Piper (Local CLI)",
  cosyvoice: "CosyVoice (Local HTTP)",
};

const UNAVAILABLE_SUFFIXES: Record<TtsProviderId, string> = {
  builtin: " — Unavailable",
  piper: " — Not configured",
  cosyvoice: " — Server offline",
};

const LOOPBACK_HOSTS = new Set(["127.0.0.1", "localhost", "::1"]);
const DIGITS_RE = /^\d+$/;

export function normalizeTtsProvider(value: unknown): TtsProviderId {
  const norm = String(value ?? "").trim().toLowerCase();
  if (norm === "piper" || norm === "cosyvoice" || norm === "builtin") {
    return norm;
  }
  return "builtin";
}

export function formatProviderOptionLabel(
  providerId: TtsProviderId,
  providers: TtsProviderInfo[],
): string {
  const base = BASE_PROVIDER_LABELS[providerId];
  const match = Array.isArray(providers)
    ? providers.find(
        (p) => p && typeof p.name === "string" && p.name.trim().toLowerCase() === providerId,
      )
    : undefined;
  if (!match) return base;
  return match.available ? `${base} — Available` : `${base}${UNAVAILABLE_SUFFIXES[providerId]}`;
}

export function validateCosyVoiceConfig(
  host: string,
  portRaw: string | number,
): { ok: true; host: string; port: number } | { ok: false; error: string } {
  let normHost = String(host ?? "").trim().toLowerCase();
  if (normHost.startsWith("[") && normHost.endsWith("]")) {
    normHost = normHost.slice(1, -1);
  }
  if (!LOOPBACK_HOSTS.has(normHost)) {
    return {
      ok: false,
      error: "CosyVoice host must be loopback (127.0.0.1, localhost, or ::1).",
    };
  }

  let port: number;
  if (typeof portRaw === "number") {
    if (!Number.isInteger(portRaw)) {
      return { ok: false, error: "CosyVoice port must be an integer between 1 and 65535." };
    }
    port = portRaw;
  } else {
    const rawStr = String(portRaw ?? "").trim();
    if (!DIGITS_RE.test(rawStr)) {
      return { ok: false, error: "CosyVoice port must be an integer between 1 and 65535." };
    }
    port = Number(rawStr);
  }

  if (port < 1 || port > 65535) {
    return { ok: false, error: "CosyVoice port must be between 1 and 65535." };
  }

  return { ok: true, host: normHost, port };
}

export function formatSpeakTestStatus(
  res:
    | {
        duration_ms?: number;
        provider_used?: string;
        fallback_used?: boolean;
        detail?: string;
      }
    | null
    | undefined,
): string {
  const ms = Math.round(Number(res?.duration_ms) || 0);
  const provider =
    typeof res?.provider_used === "string" && res.provider_used.trim()
      ? res.provider_used.trim()
      : "builtin";
  const detail = typeof res?.detail === "string" ? res.detail.trim() : "";

  if (res?.fallback_used) {
    if (detail) {
      return `Test voice fell back to ${provider}: ${detail} (${ms} ms).`;
    }
    return `Test voice fell back to ${provider} (${ms} ms).`;
  }
  return `Test voice played via ${provider} (${ms} ms).`;
}

export interface VoicePackInfo {
  id: string;
  name: string;
  provider: string;
  size_mb: number;
  downloadable: boolean;
  recommended: boolean;
  description: string;
  installed: boolean;
  active: boolean;
  paths?: Record<string, string>;
  package_installed?: boolean;
}

export interface VoicePackProgressPayload {
  pack_id?: string;
  status?: string;
  file?: string;
  completed_bytes?: number;
  total_bytes?: number | null;
  percent?: number | null;
}

export const FALLBACK_VOICE_PACKS: VoicePackInfo[] = [
  {
    id: "builtin_sapi5",
    name: "Windows Built-in Voice (SAPI5)",
    provider: "builtin",
    size_mb: 0,
    downloadable: false,
    recommended: false,
    description: "Instant offline fallback using built-in Windows voices (no download required).",
    installed: true,
    active: true,
  },
  {
    id: "kokoro_neural",
    name: "Kokoro Neural Voice Pack (54 voices)",
    provider: "builtin",
    size_mb: 136,
    downloadable: true,
    recommended: true,
    description: "Natural multi-language neural voices (quantized int8 ONNX + 54 voice styles).",
    installed: false,
    active: false,
    package_installed: true,
  },
  {
    id: "piper_en_us",
    name: "Piper Fast Local Voice (en_US Lessac)",
    provider: "piper",
    size_mb: 86,
    downloadable: true,
    recommended: false,
    description: "Ultra-fast CPU neural voice (standalone Windows Piper CLI + en_US Lessac Medium model).",
    installed: false,
    active: false,
  },
  {
    id: "cosyvoice_external",
    name: "CosyVoice (External Local Server)",
    provider: "cosyvoice",
    size_mb: 0,
    downloadable: false,
    recommended: false,
    description: "Connects to a self-hosted loopback CosyVoice HTTP server (127.0.0.1:50000).",
    installed: false,
    active: false,
  },
];

export function formatVoicePackProgress(
  prog: VoicePackProgressPayload | null | undefined,
): string {
  if (!prog || !prog.status) return "";
  const st = String(prog.status).toLowerCase();
  const file = (prog.file || "").trim();
  if (st === "extracting") {
    return file ? `Extracting ${file}...` : "Extracting voice pack...";
  }
  if (st === "installed") {
    return "Installed and ready.";
  }
  if (st === "error") {
    return file ? `Download failed (${file}).` : "Download failed.";
  }
  if (typeof prog.percent === "number" && Number.isFinite(prog.percent)) {
    const pct = Math.max(0, Math.min(100, Math.round(prog.percent)));
    return file ? `Downloading ${file} (${pct}%)...` : `Downloading (${pct}%)...`;
  }
  if (typeof prog.completed_bytes === "number" && prog.completed_bytes > 0) {
    const mb = (prog.completed_bytes / (1024 * 1024)).toFixed(1);
    return file ? `Downloading ${file} (${mb} MB)...` : `Downloading (${mb} MB)...`;
  }
  return file ? `Downloading ${file}...` : "Starting download...";
}

export function summarizeSelectedVoice(
  packs: VoicePackInfo[],
  activeProvider?: string,
): string {
  const normProv = normalizeTtsProvider(activeProvider);
  const piperPack = packs.find((p) => p.id === "piper_en_us");
  const kokoroPack = packs.find((p) => p.id === "kokoro_neural");
  const cosyPack = packs.find((p) => p.id === "cosyvoice_external");
  if (normProv === "piper" && piperPack?.installed) {
    return "Piper Fast Local Voice (Installed)";
  }
  if (normProv === "cosyvoice" && cosyPack?.installed) {
    return "CosyVoice Local Server (Connected)";
  }
  if (kokoroPack?.installed) {
    return "Kokoro Neural Voice Pack (Installed)";
  }
  return "Windows Built-in (SAPI5 — 0 MB)";
}
