import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import React, { act } from "react";
import { createRoot } from "react-dom/client";

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

vi.mock("@/components/benchmark-card", async () => {
  const React = await import("react");
  return {
    BenchmarkCard: (p: { name: string; status: string; result?: { throughput?: number | null } }) =>
      React.createElement("div", {
        "data-testid": "bench-card",
        "data-name": p.name,
        "data-status": p.status,
        "data-throughput": p.result?.throughput != null ? String(p.result.throughput) : "",
      }),
  };
});
vi.mock("@/components/gpu-info-card", async () => {
  const React = await import("react");
  return { GpuInfoCard: (p: { info: unknown; loading: boolean }) => React.createElement("div", { "data-testid": "gpu-info", "data-loading": String(p.loading), "data-supported": String((p.info as { supported?: boolean } | null)?.supported) }) };
});
vi.mock("@/components/results-summary", async () => {
  const React = await import("react");
  return { ResultsSummary: (p: { results: unknown[]; gpuName?: string }) => React.createElement("div", { "data-testid": "results-summary", "data-count": String(p.results?.length ?? 0), "data-gpu": p.gpuName ?? "" }) };
});
vi.mock("@/components/recent-runs", () => ({ RecentRuns: () => null }));
vi.mock("@/components/paper-card", () => ({ PaperCard: () => null }));
vi.mock("@/components/tab-switcher", () => ({ TabSwitcher: () => null }));
vi.mock("@/components/companion-projects", () => ({ CompanionProjects: () => null }));
vi.mock("@/lib/constants", () => ({
  LINKS: { ecDoi: "https://doi.org/x", ecDoiShort: "doi:x", repo: "https://github.com/x" },
  SITES: {
    kernelfusion: { url: "https://k", domain: "k" }, webgpudna: { url: "https://w", domain: "w" },
    zerotvm: { url: "https://z", domain: "z" }, neuropulse: { url: "https://n", domain: "n" },
  },
}));
vi.mock("@/lib/gpu-detect", () => ({
  detectGPU: async () => ({
    supported: true, adapterName: "Test GPU", vendor: "test", architecture: "arch",
    maxBufferSize: 1024, maxComputeWorkgroupSize: [256, 256, 64], maxComputeInvocationsPerWorkgroup: 256,
    features: ["a", "b"],
  }),
}));
vi.mock("@/lib/shaders", () => ({
  RASTRIGIN_SHADER: "r", NBODY_SHADER: "n", ACROBOT_SHADER: "a",
  MOUNTAINCAR_SHADER: "m", CARTPOLE_SHADER: "c", MONTECARLO_SHADER: "mc",
}));
vi.mock("@/lib/benchmark-runner", () => ({
  BenchmarkRunner: class {
    async init() {}
    async run(config: { name: string; benchmarkIterations: number; populationSize: number; dimensions: number }) {
      return {
        name: config.name, throughput: 100, meanTime: 10, minTime: 9, maxTime: 12, stdDev: 0.5,
        batchedMeanTime: 2.5, batchedThroughput: 400, iterations: config.benchmarkIterations,
        populationSize: config.populationSize, dimensions: config.dimensions, valid: true,
      };
    }
    destroy() {}
  },
}));

const { default: HomePage } = await import("@/app/page");

async function tick(n = 5) {
  for (let i = 0; i < n; i++) {
    await act(async () => { await Promise.resolve(); await new Promise((r) => setTimeout(r, 0)); });
  }
}

async function waitFor(fn: () => boolean, label: string) {
  for (let i = 0; i < 100; i++) {
    if (fn()) return;
    await tick(1);
  }
  throw new Error(`timeout waiting for ${label}`);
}

describe("submission lifecycle (HomePage)", () => {
  const originalFetch = globalThis.fetch;
  let container: HTMLDivElement;
  let root: ReturnType<typeof createRoot>;

  beforeEach(() => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
  });
  afterEach(async () => {
    await act(async () => { root.unmount(); });
    container.remove();
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  async function renderAndRun(fetchImpl: typeof fetch) {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    globalThis.fetch = ((input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({ url: String(input), init });
      return fetchImpl(input, init);
    }) as typeof fetch;
    await act(async () => { root.render(React.createElement(HomePage)); });
    await tick(4);
    const button = Array.from(container.querySelectorAll("button")).find((b) => b.textContent?.includes("Run All Benchmarks"));
    expect(button).toBeTruthy();
    await act(async () => { button!.click(); });
    await waitFor(() => calls.length >= 1, "submission fetch");
    await tick(4);
    return calls;
  }

  it("HTTP rejection is shown as rejected, keeps local results, and does not auto-retry", async () => {
    const calls = await renderAndRun((async () => new Response(JSON.stringify({ error: "Too many requests" }), { status: 429, headers: { "Content-Type": "application/json" } })) as unknown as typeof fetch);
    await tick(5);
    const status = container.querySelector('[data-testid="submission-status"]');
    expect(status?.textContent ?? "").toMatch(/rejected|not saved|Too many requests/i);
    expect(calls).toHaveLength(1);
    expect(container.querySelectorAll('[data-testid="bench-card"]').length).toBe(6);
    expect(container.querySelector('[data-testid="results-summary"]')?.getAttribute("data-count")).toBe("6");
  });

  it("network failure is uncertain (not success), keeps local results, and never auto-retries", async () => {
    const calls = await renderAndRun((async () => { throw new TypeError("Failed to fetch"); }) as unknown as typeof fetch);
    await tick(5);
    const status = container.querySelector('[data-testid="submission-status"]');
    expect(status?.textContent ?? "").toMatch(/uncertain|not confirmed|retry/i);
    expect(status?.textContent ?? "").not.toMatch(/saved|submitted successfully/i);
    expect(calls).toHaveLength(1);
    expect(container.querySelector('[data-testid="results-summary"]')?.getAttribute("data-count")).toBe("6");
  });

  it("success is shown only on verified HTTP 200 {ok:true} response", async () => {
    const calls = await renderAndRun((async () => new Response(JSON.stringify({ ok: true, id: "abc" }), { status: 200, headers: { "Content-Type": "application/json" } })) as unknown as typeof fetch);
    await waitFor(() => (container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").length > 0, "status text");
    expect(container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").toMatch(/saved|submitted|leaderboard/i);
    expect(calls).toHaveLength(1);
  });

  it("HTTP 200 with invalid/non-ok body or invalid JSON is uncertain, not success", async () => {
    await renderAndRun((async () => new Response("not json", { status: 200 })) as unknown as typeof fetch);
    await tick(5);
    expect(container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").toMatch(/uncertain|not confirmed|invalid/i);
  });

  it("HTTP 200 with {ok:false} is uncertain, not success", async () => {
    await renderAndRun((async () => new Response(JSON.stringify({ ok: false }), { status: 200, headers: { "Content-Type": "application/json" } })) as unknown as typeof fetch);
    await tick(5);
    expect(container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").toMatch(/uncertain/i);
  });

  it("shows pending while POST is in flight", async () => {
    let resolveFetch: (r: Response) => void = () => {};
    const pending = new Promise<Response>((res) => { resolveFetch = res; });
    const calls = await renderAndRun((async () => pending) as unknown as typeof fetch);
    expect(calls).toHaveLength(1);
    await waitFor(() => (container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").includes("Submitting"), "pending status");
    resolveFetch(new Response(JSON.stringify({ ok: true, id: "x" }), { status: 200, headers: { "Content-Type": "application/json" } }));
    await tick(4);
    expect(container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").toMatch(/saved/i);
  });

  it("502/504 gateway errors after possible committed write are uncertain with status, no retry", async () => {
    for (const code of [502, 504]) {
      const calls = await renderAndRun((async () => new Response("<html>Bad Gateway</html>", { status: code, headers: { "Content-Type": "text/html" } })) as unknown as typeof fetch);
      await tick(5);
      const text = container.querySelector('[data-testid="submission-status"]')?.textContent ?? "";
      expect(text).toMatch(/uncertain/i);
      expect(text).toContain(`HTTP ${code}`);
      expect(text).not.toMatch(/rejected/i);
      expect(calls).toHaveLength(1);
      expect(container.querySelector('[data-testid="results-summary"]')?.getAttribute("data-count")).toBe("6");
      // new test iteration needs fresh component
      await act(async () => { root.unmount(); });
      container.remove();
      container = document.createElement("div");
      document.body.appendChild(container);
      root = createRoot(container);
    }
  });

  it("unexpected 4xx/408/500/redirect/400-nonJSON are uncertain; exact 400 JSON is rejected", async () => {
    // 408 and 500 and 403
    for (const code of [408, 403, 500]) {
      const calls = await renderAndRun((async () => new Response("gateway", { status: code })) as unknown as typeof fetch);
      await tick(4);
      const text = container.querySelector('[data-testid="submission-status"]')?.textContent ?? "";
      expect(text).toMatch(/uncertain/i);
      expect(text).toContain(`HTTP ${code}`);
      expect(calls).toHaveLength(1);
      await act(async () => { root.unmount(); });
      container.remove();
      container = document.createElement("div");
      document.body.appendChild(container);
      root = createRoot(container);
    }
    // 400 non-JSON: not provably route contract -> uncertain
    {
      const calls = await renderAndRun((async () => new Response("bad gateway", { status: 400 })) as unknown as typeof fetch);
      await tick(4);
      expect(container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").toMatch(/uncertain/i);
      expect(calls).toHaveLength(1);
      await act(async () => { root.unmount(); });
      container.remove();
      container = document.createElement("div");
      document.body.appendChild(container);
      root = createRoot(container);
    }
    // 400 + {error} route contract => rejected
    {
      const calls = await renderAndRun((async () => new Response(JSON.stringify({ error: "Invalid submission" }), { status: 400, headers: { "Content-Type": "application/json" } })) as unknown as typeof fetch);
      await tick(4);
      const text = container.querySelector('[data-testid="submission-status"]')?.textContent ?? "";
      expect(text).toMatch(/rejected/i);
      expect(text).toContain("HTTP 400");
      expect(text).toContain("Invalid submission");
      expect(calls).toHaveLength(1);
    }
  });

  it("StrictMode double-effect does not issue duplicate POST", async () => {
    // Ensure even a second strict-mode dynamic import of the real gpu-detect
    // module reports a supported adapter (guard behavior is what's under test).
    Object.defineProperty(navigator, "gpu", {
      configurable: true,
      value: {
        requestAdapter: async () => ({
          info: { device: "Test GPU", vendor: "test", architecture: "arch" },
          features: new Set(["a"]),
          requestDevice: async () => ({
            limits: { maxBufferSize: 1024, maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupSizeY: 256, maxComputeWorkgroupSizeZ: 64, maxComputeInvocationsPerWorkgroup: 256 },
            destroy() {},
          }),
        }),
      },
    });
    const calls: string[] = [];
    globalThis.fetch = ((input: RequestInfo | URL) => {
      calls.push(String(input));
      return Promise.resolve(new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } }));
    }) as typeof fetch;
    await act(async () => { root.render(React.createElement(React.StrictMode, null, React.createElement(HomePage))); });
    const getButton = () => Array.from(container.querySelectorAll("button")).find((b) => b.textContent?.includes("Run All Benchmarks"));
    for (let i = 0; i < 40; i++) {
      const b = getButton();
      if (b && !b.disabled) break;
      await tick(1);
    }
    const button = getButton();
    expect(button?.disabled).toBe(false);
    await act(async () => { button!.click(); });
    await waitFor(() => calls.length >= 1, "submission fetch");
    await tick(8);
    expect(calls).toHaveLength(1);
    delete (navigator as unknown as Record<string, unknown>)["gpu"];
  });

  it("ignores stale response from a previous run after Run Again", async () => {
    const resolvers: Array<(r: Response) => void> = [];
    globalThis.fetch = ((_input: RequestInfo | URL) => {
      return new Promise<Response>((res) => resolvers.push(res));
    }) as typeof fetch;
    await act(async () => { root.render(React.createElement(HomePage)); });
    await tick(4);
    const runBtn = () => Array.from(container.querySelectorAll("button")).find((b) => b.textContent?.includes("Run All Benchmarks") || b.textContent?.includes("Run Again"))!;
    await act(async () => { runBtn().click(); });
    await waitFor(() => resolvers.length === 1, "first fetch");
    await waitFor(() => (container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").includes("Submitting"), "pending");
    // Start a new run while first POST is still pending.
    await act(async () => { runBtn().click(); });
    await waitFor(() => resolvers.length === 2, "second fetch");
    await tick(3);
    // Resolve the second (current run) first as success.
    await act(async () => { resolvers[1]!(new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } })); });
    await waitFor(() => (container.querySelector('[data-testid="submission-status"]')?.textContent ?? "").match(/saved/i) !== null, "second success");
    // Late failure from the stale first run must not overwrite current status.
    await act(async () => { resolvers[0]!(new Response(JSON.stringify({ error: "too many" }), { status: 429, headers: { "Content-Type": "application/json" } })); });
    await tick(4);
    const text = container.querySelector('[data-testid="submission-status"]')?.textContent ?? "";
    expect(text).toMatch(/saved/i);
    expect(text).not.toMatch(/rejected|uncertain/);
  });
});
