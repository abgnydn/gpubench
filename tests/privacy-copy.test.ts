import { describe, it, expect, vi, afterEach } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import React, { act } from "react";
import { createRoot } from "react-dom/client";

(globalThis as unknown as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

vi.mock("@/components/companion-projects", () => ({ CompanionProjects: () => null }));
vi.mock("@/components/benchmark-card", () => ({ BenchmarkCard: () => null }));
vi.mock("@/components/gpu-info-card", () => ({ GpuInfoCard: () => null }));
vi.mock("@/components/results-summary", () => ({ ResultsSummary: () => null }));
vi.mock("@/components/recent-runs", () => ({ RecentRuns: () => null }));
vi.mock("@/components/paper-card", () => ({ PaperCard: () => null }));
vi.mock("@/components/tab-switcher", () => ({ TabSwitcher: () => null }));
vi.mock("@/lib/constants", () => ({
  LINKS: { ecDoi: "https://doi.org/x", ecDoiShort: "doi:x", repo: "https://github.com/x" },
  SITES: {
    kernelfusion: { url: "https://k", domain: "k" }, webgpudna: { url: "https://w", domain: "w" },
    zerotvm: { url: "https://z", domain: "z" }, neuropulse: { url: "https://n", domain: "n" },
  },
}));

const { default: PrivacyPage } = await import("@/app/privacy/page");
const { default: HomePage } = await import("@/app/page");

describe("privacy copy matches stored telemetry", () => {
  let container: HTMLDivElement;
  let root: ReturnType<typeof createRoot>;
  afterEach(async () => {
    if (root) await act(async () => { root.unmount(); });
    container?.remove();
    vi.restoreAllMocks();
  });

  it("privacy page discloses public rows and transient IP rate limiting accurately", async () => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    await act(async () => { root.render(React.createElement(PrivacyPage)); });
    const text = container.textContent ?? "";
    // Public rows are disclosed (old copy falsely said submissions are never published).
    expect(text).toMatch(/public/i);
    expect(text).toMatch(/results table|public API/i);
    expect(text).not.toMatch(/never published/i);
    // IP rate limiting described from app code; provider behavior marked unverified.
    expect(text).toMatch(/source IP/i);
    expect(text).toMatch(/rate[ -]?limit/i);
    expect(text).toMatch(/not verified by app source/i);
    expect(text).not.toMatch(/IP addresses \(not logged\)/i);
    // No broad absolute privacy/provider/deletion guarantees.
    expect(text).not.toMatch(/Nothing personal/i);
    expect(text).not.toMatch(/anonymous/i);
    expect(text).not.toMatch(/No cookies or personal data are collected/i);
    expect(text).not.toMatch(/not logged/i);
    expect(text).not.toMatch(/never published/i);
    expect(text).not.toMatch(/cannot be identified or deleted/i);
    // Device metadata combination caveat and UUID reality are disclosed.
    expect(text).toMatch(/identifying when combined/i);
    expect(text).toMatch(/random (row )?UUID/i);
    expect(text).not.toMatch(/No data is hidden.*never/i);
  });

  it("README and transformer consent avoid absolute privacy/provider claims", () => {
    const readme = readFileSync(resolve(process.cwd(), "README.md"), "utf8");
    const transformer = readFileSync(resolve(process.cwd(), "src/app/transformer/page.tsx"), "utf8");
    for (const [name, text] of [["README", readme], ["transformer", transformer]] as const) {
      expect({ name, match: /anonymous/i.test(text) }).toEqual({ name, match: false });
      expect({ name, match: /no personal data/i.test(text) }).toEqual({ name, match: false });
      expect({ name, match: /no IP logging/i.test(text) }).toEqual({ name, match: false });
    }
    expect(readme).toMatch(/no account, name, email, or source IP/i);
    expect(readme).toMatch(/not verified by app source/i);
    expect(transformer).toMatch(/no\s+account, name, email, or source IP/i);
    expect(transformer).toMatch(/not verified by app source/i);
  });

  it("home consent discloses public submission, stored device fields, transient IP rate limit", async () => {
    container = document.createElement("div");
    document.body.appendChild(container);
    root = createRoot(container);
    await act(async () => { root.render(React.createElement(HomePage)); });
    const text = container.textContent ?? "";
    expect(text).toMatch(/public results table/i);
    expect(text).toMatch(/browser\/OS/i);
    expect(text).toMatch(/screen size/i);
    expect(text).toMatch(/source IP/i);
    expect(text).toMatch(/rate limiting/i);
    expect(text).toMatch(/not verified by app source/i);
    expect(text).not.toMatch(/No personal information is collected/i);
    expect(text).not.toMatch(/anonymous/i);
  });
});
