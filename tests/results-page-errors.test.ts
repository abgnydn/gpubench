import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import React, { act } from "react";
import { createRoot } from "react-dom/client";

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

vi.mock("@/components/tab-switcher", () => ({ TabSwitcher: () => null }));
vi.mock("@/components/companion-projects", () => ({ CompanionProjects: () => null }));
vi.mock("@/components/share-buttons", () => ({ ShareButtons: () => null }));
vi.mock("@/lib/constants", () => ({ LINKS: { ecDoi: "x", ecDoiShort: "x", repo: "x" } }));

const { default: ResultsPage } = await import("@/app/results/page");

async function tick(n = 5) {
  for (let i = 0; i < n; i++) {
    await act(async () => { await Promise.resolve(); await new Promise((r) => setTimeout(r, 0)); });
  }
}
async function waitFor(fn: () => boolean, label: string) {
  for (let i = 0; i < 80; i++) {
    if (fn()) return;
    await tick(1);
  }
  throw new Error(`timeout: ${label}`);
}

const computeJson = {
  total: 1, page: 1, totalPages: 1,
  rows: [{
    gpu_name: "Prior GPU", gpu_vendor: "v", gpu_arch: "a", score: 123,
    rastrigin_gps: 10, nbody_gps: null, acrobot_gps: null, mountaincar_gps: null,
    cartpole_gps: null, montecarlo_gps: null, browser: "Chrome", os: "macOS", is_mobile: false,
    created_at: new Date().toISOString(),
  }],
};
const emptyJson = { total: 0, page: 1, totalPages: 0, rows: [] };
const error503 = () => new Response(JSON.stringify({ error: "Results unavailable" }), { status: 503, headers: { "Content-Type": "application/json" } });

describe("ResultsPage distinguishes empty data from API failure", () => {
  let container: HTMLDivElement;
  let root: ReturnType<typeof createRoot>;
  const originalFetch = globalThis.fetch;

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

  it("shows unavailable state on initial 503 (not fake empty) and recovers via explicit Retry", async () => {
    let fail = true;
    let calls = 0;
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      calls++;
      const url = String(input);
      if (fail) return error503();
      if (url.includes("/api/results")) return new Response(JSON.stringify(computeJson), { status: 200, headers: { "Content-Type": "application/json" } });
      return new Response(JSON.stringify(emptyJson), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;

    await act(async () => { root.render(React.createElement(ResultsPage)); });
    await tick(6);
    const text = container.textContent ?? "";
    expect(text).toMatch(/unavailable|could not load|failed to load/i);
    expect(text).not.toContain("No results found");
    // No new polling: only the initial three loads happened.
    expect(calls).toBe(3);

    fail = false;
    const retry = Array.from(container.querySelectorAll("button")).find((b) => /retry/i.test(b.textContent ?? ""));
    expect(retry).toBeTruthy();
    await act(async () => { retry!.click(); });
    await waitFor(() => (container.textContent ?? "").includes("Prior GPU"), "rows after retry");
    expect(container.textContent ?? "").not.toMatch(/unavailable|could not load|failed to load/i);
    expect(calls).toBe(4);
  });

  it("retains previously loaded rows when a later fetch returns 503", async () => {
    let failCompute = false;
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.includes("/api/results")) {
        if (failCompute) return error503();
        return new Response(JSON.stringify(computeJson), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      return new Response(JSON.stringify(emptyJson), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as typeof fetch;

    await act(async () => { root.render(React.createElement(ResultsPage)); });
    await waitFor(() => (container.textContent ?? "").includes("Prior GPU"), "initial row");
    failCompute = true;
    // Trigger a refetch via sort click on GPU header.
    const gpuHeader = Array.from(container.querySelectorAll("th")).find((th) => th.textContent?.trim().startsWith("GPU"));
    expect(gpuHeader).toBeTruthy();
    await act(async () => { gpuHeader!.click(); });
    await waitFor(() => /unavailable|could not load|failed to load/i.test(container.textContent ?? ""), "error banner");
    // Previous row/total retained; not replaced by empty state.
    expect(container.textContent ?? "").toContain("Prior GPU");
    expect(container.textContent ?? "").not.toContain("No results found");
  });

  it("genuine 200 empty rows still render No results found without unavailable banner", async () => {
    globalThis.fetch = (async () => new Response(JSON.stringify(emptyJson), { status: 200, headers: { "Content-Type": "application/json" } })) as typeof fetch;
    await act(async () => { root.render(React.createElement(ResultsPage)); });
    await tick(6);
    expect(container.textContent ?? "").toContain("No results found");
    expect(container.textContent ?? "").not.toMatch(/unavailable|could not load|failed to load/i);
    const footerText = container.textContent ?? "";
    expect(footerText).not.toMatch(/All data is anonymous/i);
    expect(footerText).not.toMatch(/No personal data/i);
    expect(footerText).toMatch(/No account, name, email, or source IP is attached/i);
    expect(footerText).toMatch(/random row UUID/i);
  });
});
