import { describe, it, expect } from "vitest";
import React, { act } from "react";
import { createRoot } from "react-dom/client";
import { protocolBadge, aggregateProtocolLabel } from "@/lib/protocol-labels";
import { RecentRuns } from "@/components/recent-runs";

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

describe("protocol labels", () => {
  it("badges current, legacy, and unknown versions with accessible text", () => {
    expect(protocolBadge(2, 2)).toEqual({ text: "v2", ariaLabel: "Benchmark protocol version 2 (current)", known: true, current: true });
    expect(protocolBadge(1, 2)).toEqual({ text: "v1", ariaLabel: "Benchmark protocol version 1 (legacy, not directly comparable with v2)", known: true, current: false });
    expect(protocolBadge(undefined, 2)).toEqual({ text: "version unknown", ariaLabel: "Benchmark protocol version unknown", known: false, current: false });
    expect(protocolBadge(null, 2).known).toBe(false);
    expect(protocolBadge("2", 2).known).toBe(false);
  });

  it("aggregate labels are honest about mixed/no data", () => {
    expect(aggregateProtocolLabel([2], 2)).toBe("Aggregates: protocol v2 (current)");
    expect(aggregateProtocolLabel([1, 2], 2)).toBe("Aggregates mix protocol versions v1, v2 — not directly comparable");
    expect(aggregateProtocolLabel([1], 2)).toContain("not directly comparable");
    expect(aggregateProtocolLabel([], 2)).toBe("No current-protocol aggregate data");
    expect(aggregateProtocolLabel(undefined, 2)).toBe("No current-protocol aggregate data");
  });

  it("RecentRuns renders protocol badges, aggregate label, and comparability link", async () => {
    const originalFetch = globalThis.fetch;
    const container = document.createElement("div");
    document.body.appendChild(container);
    const root = createRoot(container);
    globalThis.fetch = (async () => new Response(JSON.stringify({
      total: 2,
      aggregatedProtocols: [1, 2],
      recent: [
        { gpu_name: "Current GPU", score: 300, browser: "Chrome", os: "macOS", is_mobile: false, created_at: new Date().toISOString(), bench_version: 2 },
        { gpu_name: "Legacy GPU", score: 100, browser: "Chrome", os: "macOS", is_mobile: false, created_at: new Date().toISOString() },
      ],
    }), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;

    await act(async () => { root.render(React.createElement(RecentRuns)); });
    await act(async () => { await new Promise((r) => setTimeout(r, 10)); });

    expect(container.querySelector('[aria-label="Benchmark protocol version 2 (current)"]')).not.toBeNull();
    expect(container.querySelector('[aria-label="Benchmark protocol version unknown"]')).not.toBeNull();
    expect(container.querySelector('[data-testid="aggregate-protocol-label"]')?.textContent)
      .toContain("not directly comparable");
    const link = container.querySelector('a[href="/why#benchmark-protocol"]');
    expect(link).not.toBeNull();
    expect(link?.getAttribute("aria-label")).toContain("comparability");

    await act(async () => { root.unmount(); });
    container.remove();
    globalThis.fetch = originalFetch;
  });
});
