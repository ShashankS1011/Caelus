export interface CloudTestResult {
  status?: string;
  message?: string;
  model_count?: number;
}

export interface CloudTestUiState {
  ok?: boolean;
  msg: string;
  testing?: boolean;
  kind?: "ok" | "auth_error" | "quota_error" | "network_error";
}

export function classifyCloudTestResult(res: CloudTestResult | null | undefined): CloudTestUiState {
  const ok = res?.status === "online";
  if (ok) {
    const count = typeof res?.model_count === "number" ? res.model_count : 1;
    return {
      testing: false,
      ok: true,
      kind: "ok",
      msg: `Connected (${count} model(s) visible)`,
    };
  }
  const rawMsg = String(res?.message || "Could not reach provider").trim();
  const low = rawMsg.toLowerCase();
  let kind: CloudTestUiState["kind"] = "network_error";
  if (low.includes("invalid api key") || low.includes("authentication failed") || low.includes("api key not configured")) {
    kind = "auth_error";
  } else if (low.includes("rate limited") || low.includes("quota exceeded") || low.includes("429")) {
    kind = "quota_error";
  }
  return {
    testing: false,
    ok: false,
    kind,
    msg: rawMsg,
  };
}

export function formatProviderTabBadge(
  configured: boolean | undefined,
  testState: CloudTestUiState | null | undefined,
): string {
  if (testState && testState.testing) return "...";
  if (testState && testState.ok === false) return "!";
  if (testState && testState.ok === true) return "✓";
  return configured ? "✓" : "";
}

export function shouldShowLocalOnlyCloudWarning(
  gatewayPolicy: string | null | undefined,
  testState: CloudTestUiState | null | undefined,
): boolean {
  return String(gatewayPolicy || "").trim().toLowerCase() === "local_only" && testState?.ok === true;
}
