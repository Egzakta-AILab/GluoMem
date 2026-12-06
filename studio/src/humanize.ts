const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function isMacPlatform(): boolean {
  if (typeof navigator === "undefined") return false;
  return /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent);
}

export function shortcutKeyLabel(): string {
  return isMacPlatform() ? "⌘K" : "Ctrl+K";
}

export function formatShortDate(iso?: string | null): string {
  if (!iso) return "";
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  if (!m) return iso.slice(0, 10);
  const monthIdx = Number(m[2]) - 1;
  const day = Number(m[3]);
  return `${MONTHS[monthIdx] ?? m[2]} ${day}, ${m[1]}`;
}

export function formatCompactDate(iso?: string | null): string {
  return formatShortDate(iso).replace(/, \d{4}$/, "");
}

export function formatRelationVerb(raw: string): string {
  return raw.toLowerCase().replace(/_/g, " ");
}

export function formatEntityType(raw: string): string {
  if (!raw) return "Topic";
  const norm = raw.toLowerCase().replace(/_/g, " ");
  return norm.charAt(0).toUpperCase() + norm.slice(1);
}

export function formatSourceOrigin(source: string): string {
  switch (source) {
    case "user_stated":
      return "From chat";
    case "explicit_memory":
      return "Saved directly";
    case "tool_verified":
      return "Tool output";
    case "agent_inferred":
      return "Inferred";
    case "import":
      return "Imported";
    case "workspace":
      return "Workspace doc";
    case "team_sync":
      return "Team sync";
    case "personal":
      return "Personal";
    case "system":
      return "System";
    default:
      return source.replace(/_/g, " ");
  }
}

export function formatSourceType(type: string): string {
  switch (type) {
    case "chat_turn":
      return "Chat";
    case "document":
      return "Document";
    case "tool_output":
      return "Tool output";
    case "explicit_memory":
      return "Direct entry";
    default:
      return type.replace(/_/g, " ");
  }
}

export function formatKindLabel(kind: string): string {
  switch (kind) {
    case "preference":
      return "Rule";
    case "decision":
      return "Decision";
    case "fact":
      return "Fact";
    case "procedure":
      return "Playbook";
    case "profile":
      return "Profile";
    case "episode":
      return "Event";
    case "correction":
      return "Correction";
    case "summary":
      return "Summary";
    default:
      return kind.charAt(0).toUpperCase() + kind.slice(1);
  }
}

export function formatStatusLabel(status: string, trust?: string): string {
  if (trust === "quarantined") return "Quarantined";
  switch (status) {
    case "active":
      return "Active";
    case "candidate":
      return "Pending review";
    case "superseded":
      return "Replaced";
    case "expired":
      return "Expired";
    case "forgotten":
    case "tombstoned":
      return "Erased";
    default:
      return status;
  }
}

export function formatFrameRole(frameType: "I" | "P" | "B"): string {
  if (frameType === "B") return "Correction";
  if (frameType === "P") return "Update";
  return "Initial";
}

export function formatRecallOutcome(outcome: string): string {
  switch (outcome) {
    case "returned":
      return "Included";
    case "below_threshold":
      return "Below relevance cutoff";
    case "budget_cutoff":
      return "Over token budget";
    case "limit_cutoff":
      return "Past top-K limit";
    default:
      return outcome.replace(/_/g, " ");
  }
}

export function formatProcedureStatus(status: string): string {
  switch (status) {
    case "tested":
      return "Verified";
    case "supported":
      return "Supported";
    case "hypothesis":
      return "Draft";
    case "refuted":
      return "Refuted";
    default:
      return status;
  }
}

export function formatErasureReason(reason: string): string {
  switch (reason) {
    case "user_forgot":
    case "forget":
      return "Erased by user";
    case "source_retracted":
    case "retract":
      return "Source deleted";
    case "expired":
      return "Expired";
    default:
      return reason.replace(/_/g, " ");
  }
}

export function matchStrengthLabel(score: number, outcome: string): {
  label: string;
  tone: "strong" | "good" | "muted";
} {
  if (outcome !== "returned") {
    return { label: "Excluded", tone: "muted" };
  }
  if (score >= 0.028) {
    return { label: "Strong match", tone: "strong" };
  }
  return { label: "Match", tone: "good" };
}
