// Human-readable benchmark protocol provenance labels. Pure helpers so the
// same wording is used in the recent feed, results table, and tests.

export interface ProtocolBadge {
  /** Short visible text, e.g. "v2" or "version unknown". */
  text: string;
  /** Accessible expansion (used as aria-label/title). */
  ariaLabel: string;
  known: boolean;
  current: boolean;
}

export function protocolBadge(version: unknown, currentVersion: number): ProtocolBadge {
  const v = typeof version === "number" && Number.isFinite(version) ? version : null;
  if (v === null) {
    return {
      text: "version unknown",
      ariaLabel: "Benchmark protocol version unknown",
      known: false,
      current: false,
    };
  }
  const current = v === currentVersion;
  return {
    text: `v${v}`,
    ariaLabel: current
      ? `Benchmark protocol version ${v} (current)`
      : `Benchmark protocol version ${v} (legacy, not directly comparable with v${currentVersion})`,
    known: true,
    current,
  };
}

export function aggregateProtocolLabel(versions: unknown, currentVersion: number): string {
  const list = Array.isArray(versions)
    ? versions.filter((v): v is number => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b)
    : [];
  if (list.length === 0) return "No current-protocol aggregate data";
  const unique = [...new Set(list)];
  if (unique.length === 1 && unique[0] === currentVersion) {
    return `Aggregates: protocol v${currentVersion} (current)`;
  }
  const names = unique.map((v) => `v${v}`).join(", ");
  const hasLegacy = unique.some((v) => v !== currentVersion);
  return hasLegacy
    ? `Aggregates mix protocol versions ${names} — not directly comparable`
    : `Aggregates: protocol ${names}`;
}
