// @vitest-environment node
/**
 * D1 read failures must be truthful HTTP 503 errors (not HTTP 200 fake empty
 * results) and must not be cached.
 */
import { describe, it, expect, vi, beforeAll } from "vitest";

vi.mock("@opennextjs/cloudflare", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const sqlite = new DatabaseSync(":memory:");
  (globalThis as Record<string, unknown>)["__testSqlite"] = sqlite;
  class FakePrepared {
    private params: unknown[] = [];
    constructor(private text: string) {}
    bind(...v: unknown[]) { this.params = v; return this; }
    async all() {
      if ((globalThis as Record<string, unknown>)["__fail"] && /^\s*SELECT/i.test(this.text)) {
        throw new Error("D1_ERROR: daily read limit exceeded (synthetic)");
      }
      const stmt = sqlite.prepare(this.text);
      if (/^\s*(SELECT|PRAGMA|EXPLAIN)/i.test(this.text)) return { results: stmt.all(...(this.params as never[])) };
      stmt.run(...(this.params as never[]));
      return { results: [] };
    }
  }
  return { getCloudflareContext: () => ({ env: { DB: { prepare: (q: string) => new FakePrepared(q) } } }) };
});
function setFail(v: boolean) { (globalThis as Record<string, unknown>)["__fail"] = v; }

const ENDPOINTS = [
  "/api/results?all=true&page=1",
  "/api/results",
  "/api/results?recent=1",
  "/api/transformer-results?all=true&page=1",
  "/api/transformer-results",
  "/api/device?all=true&filter=p2p&page=1",
  "/api/device",
];

beforeAll(async () => {
  await import("@opennextjs/cloudflare");
});

describe("API read failures are truthful 503 (not fake 200 empty)", () => {
  it("all list endpoints return 503 with error and no-store on synthetic D1 failure", async () => {
    const routeFor = async (path: string) => {
      if (path.startsWith("/api/results")) return (await import("@/app/api/results/route")).GET;
      if (path.startsWith("/api/transformer-results")) return (await import("@/app/api/transformer-results/route")).GET;
      return (await import("@/app/api/device/route")).GET;
    };
    for (const path of ENDPOINTS) {
      setFail(true);
      const GET = await routeFor(path);
      const res = await GET(new Request(`http://test${path}`));
      const body = await res.json();
      const cc = res.headers.get("Cache-Control") ?? "";
      expect({ path, status: res.status }).toEqual({ path, status: 503 });
      expect(typeof body.error).toBe("string");
      expect(body.error.length).toBeGreaterThan(0);
      // No fake empty success metadata and no public caching of errors.
      expect(JSON.stringify(body)).not.toMatch(/"total":0/);
      expect(cc).toContain("no-store");
      expect(cc).not.toContain("s-maxage");
      setFail(false);
    }
  });

  it("valid requests still return 200 and normal caching", async () => {
    setFail(false);
    const results = await (await import("@/app/api/results/route")).GET(new Request("http://test/api/results?all=true&page=1"));
    expect(results.status).toBe(200);
    expect(results.headers.get("Cache-Control")).toContain("s-maxage");
    const transformer = await (await import("@/app/api/transformer-results/route")).GET(new Request("http://test/api/transformer-results?all=true&page=1"));
    expect(transformer.status).toBe(200);
    const device = await (await import("@/app/api/device/route")).GET(new Request("http://test/api/device?all=true&page=1"));
    expect(device.status).toBe(200);
  });
});
