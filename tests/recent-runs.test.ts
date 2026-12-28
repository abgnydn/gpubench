import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import React, { act } from "react";
import { createRoot } from "react-dom/client";

// React 19 act() requires this flag in test environments.
(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

import { RecentRuns } from "@/components/recent-runs";

async function flush() {
  await act(async () => {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  });
}

describe("RecentRuns polling", () => {
  const originalFetch = globalThis.fetch;
  const originalVisibility = Object.getOwnPropertyDescriptor(document, "visibilityState");
  let container: HTMLDivElement;
  let root: ReturnType<typeof createRoot>;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "visible" });
  });

  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    globalThis.fetch = originalFetch;
    if (originalVisibility) Object.defineProperty(document, "visibilityState", originalVisibility);
    else delete (document as unknown as Record<string, unknown>)["visibilityState"];
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("polls the lightweight recent endpoint, pauses when hidden, resumes when visible", async () => {
    vi.useFakeTimers();
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), init });
      return new Response(JSON.stringify({
        total: 42,
        recent: [{ gpu_name: "Test GPU", score: 100, browser: "Chrome", os: "macOS", is_mobile: false, created_at: new Date().toISOString() }],
      }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;

    await act(async () => { root.render(React.createElement(RecentRuns)); });
    await flush();

    // initial fetch uses lightweight endpoint and does not force no-store
    expect(calls.length).toBe(1);
    expect(calls[0]?.url).toContain("recent=1");
    expect(calls[0]?.init?.cache).toBeUndefined();

    // visible interval fires
    await act(async () => { await vi.advanceTimersByTimeAsync(30_000); });
    await flush();
    expect(calls.length).toBe(2);
    expect(calls[1]?.url).toContain("recent=1");

    // hide tab: no more polling
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "hidden" });
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
    await act(async () => { await vi.advanceTimersByTimeAsync(90_000); });
    await flush();
    expect(calls.length).toBe(2);

    // become visible: resumes with immediate fetch
    Object.defineProperty(document, "visibilityState", { configurable: true, get: () => "visible" });
    await act(async () => { document.dispatchEvent(new Event("visibilitychange")); });
    await flush();
    expect(calls.length).toBe(3);
    expect(calls[2]?.url).toContain("recent=1");
  });

  it("keeps last successful total when a poll fails or omits total", async () => {
    vi.useFakeTimers();
    let n = 0;
    globalThis.fetch = vi.fn(async () => {
      n++;
      if (n === 1) {
        return new Response(JSON.stringify({
          total: 42,
          recent: [{ gpu_name: "Test GPU", score: 100, browser: "Chrome", os: "macOS", is_mobile: false, created_at: new Date().toISOString() }],
        }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      // error-like response: no total (server recent=1 error shape)
      return new Response(JSON.stringify({ recent: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;

    await act(async () => { root.render(React.createElement(RecentRuns)); });
    await flush();
    expect(container.textContent).toContain("42");

    await act(async () => { await vi.advanceTimersByTimeAsync(30_000); });
    await flush();
    // total must not be wiped/zeroed
    expect(container.textContent).toContain("42");
    expect(container.textContent).not.toContain("0 total");
  });
});
