// @vitest-environment node
/**
 * Pagination validation for all three ?all=true endpoints. Invalid page
 * params must never reach SQLite/D1 (NaN/Infinity/fractional/unsafe offsets)
 * or be masked as a fake empty 200 success; valid pages keep their response.
 */
import { describe, it, expect, vi, beforeAll } from "vitest";

let queryCount = 0;
vi.mock("@opennextjs/cloudflare", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const sqlite = new DatabaseSync(":memory:");
  (globalThis as Record<string, unknown>)["__testSqlite"] = sqlite;
  class FakePrepared {
    private params: unknown[] = [];
    constructor(private text: string) {}
    bind(...v: unknown[]) { this.params = v; return this; }
    async all() {
      if (/^\s*SELECT/i.test(this.text)) queryCount++;
      const stmt = sqlite.prepare(this.text);
      if (/^\s*(SELECT|PRAGMA|EXPLAIN)/i.test(this.text)) return { results: stmt.all(...(this.params as never[])) };
      stmt.run(...(this.params as never[]));
      return { results: [] };
    }
  }
  return { getCloudflareContext: () => ({ env: { DB: { prepare: (q: string) => new FakePrepared(q) } } }) };
});

const ROUTES = [
  { name: "results", path: "/api/results", importPath: "@/app/api/results/route", table: "benchmark_runs" },
  { name: "transformer", path: "/api/transformer-results", importPath: "@/app/api/transformer-results/route", table: "transformer_runs" },
  { name: "device", path: "/api/device", importPath: "@/app/api/device/route", table: "device_sessions" },
] as const;

beforeAll(async () => {
  await import("@opennextjs/cloudflare");
});

describe("API pagination validation", () => {
  it("valid page=1 preserves response contract on all endpoints", async () => {
    for (const r of ROUTES) {
      const mod = await import(r.importPath);
      const res = await mod.GET(new Request(`http://test${r.path}?all=true&page=1`));
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.page).toBe(1);
      expect(Array.isArray(body.rows)).toBe(true);
      expect(typeof body.total).toBe("number");
      expect(typeof body.totalPages).toBe("number");
    }
  });

  it("invalid page params rejected with 400 and zero DB queries on all endpoints", async () => {
    const invalid = ["abc", "NaN", "Infinity", "1.5", "0", "-1", "9007199254740992"];
    for (const r of ROUTES) {
      const mod = await import(r.importPath);
      for (const page of invalid) {
        queryCount = 0;
        const res = await mod.GET(new Request(`http://test${r.path}?all=true&page=${encodeURIComponent(page)}`));
        expect({ route: r.name, page, status: res.status }).toEqual({ route: r.name, page, status: 400 });
        const body = await res.json();
        expect(body.error).toBe("Invalid page");
        expect({ route: r.name, page, queries: queryCount }).toEqual({ route: r.name, page, queries: 0 });
      }
    }
  });

  it("valid page=2 computes offset and returns page metadata", async () => {
    for (const r of ROUTES) {
      const mod = await import(r.importPath);
      const res = await mod.GET(new Request(`http://test${r.path}?all=true&page=2`));
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.page).toBe(2);
      expect(Array.isArray(body.rows)).toBe(true);
    }
  });
});
