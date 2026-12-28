// @vitest-environment node
/**
 * Regression: /api/results feed must not trigger full-table aggregation scans
 * per poll. Uses real route handlers with mock D1 (node:sqlite) and fake
 * Cache API. Query counts/row budgets are observable.
 */
import { describe, it, expect, vi, beforeAll, beforeEach } from "vitest";
import type { DatabaseSync } from "node:sqlite";

interface CacheEntry { response: Response; expiresAt: number; }
class FakeCache {
  store = new Map<string, CacheEntry>();
  puts = 0;
  async match(request: Request | string): Promise<Response | undefined> {
    const url = typeof request === "string" ? request : request.url;
    const entry = this.store.get(url);
    if (!entry) return undefined;
    if (Date.now() >= entry.expiresAt) { this.store.delete(url); return undefined; }
    return entry.response.clone();
  }
  async put(request: Request | string, response: Response): Promise<void> {
    this.puts++;
    const url = typeof request === "string" ? request : request.url;
    const cc = response.headers.get("Cache-Control") ?? "";
    const m = /(?:s-maxage|max-age)=(\d+)/.exec(cc);
    const ttl = m ? Number(m[1]) : 0;
    this.store.set(url, { response: response.clone(), expiresAt: Date.now() + ttl * 1000 });
  }
  reset() { this.store.clear(); this.puts = 0; }
}

const queryLog: { text: string; rowsRead: number }[] = [];
const fakeCache = new FakeCache();

vi.mock("@opennextjs/cloudflare", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const sqlite = new DatabaseSync(":memory:");
  (globalThis as Record<string, unknown>)["__testSqlite"] = sqlite;

  class FakePrepared {
    private params: unknown[] = [];
    constructor(private text: string) {}
    bind(...values: unknown[]) { this.params = values; return this; }
    async all() {
      if ((globalThis as Record<string, unknown>)["__failSelect"] && /^\s*SELECT/i.test(this.text) && this.text.includes("benchmark_runs")) {
        throw new Error("injected D1 failure");
      }
      const stmt = sqlite.prepare(this.text);
      if (/^\s*(SELECT|PRAGMA|EXPLAIN)/i.test(this.text)) {
        const results = stmt.all(...(this.params as never[]));
        queryLog.push({ text: this.text, rowsRead: results.length });
        return { results };
      }
      stmt.run(...(this.params as never[]));
      queryLog.push({ text: this.text, rowsRead: 0 });
      return { results: [] };
    }
  }
  return { getCloudflareContext: () => ({ env: { DB: { prepare: (q: string) => new FakePrepared(q) } } }) };
});

const sqlite = () => (globalThis as Record<string, unknown>)["__testSqlite"] as DatabaseSync;
function setFailSelect(v: boolean) { (globalThis as Record<string, unknown>)["__failSelect"] = v; }

const validSubmission = {
  gpuName: "Test GPU 9000", gpuVendor: "testcorp", gpuArch: "arch-1",
  score: 100, benchVersion: 2,
  rastrigin: 100, rastriginMean: 10, rastriginMin: 9, rastriginMax: 12, rastriginStd: 0.5, rastriginBatched: 400,
  nbody: 100, nbodyMean: 10, nbodyMin: 9, nbodyMax: 12, nbodyStd: 0.5, nbodyBatched: 400,
  acrobot: 100, acrobotMean: 10, acrobotMin: 9, acrobotMax: 12, acrobotStd: 0.5, acrobotBatched: 400,
  mountaincar: 100, mountaincarMean: 10, mountaincarMin: 9, mountaincarMax: 12, mountaincarStd: 0.5, mountaincarBatched: 400,
  cartpole: 100, cartpoleMean: 10, cartpoleMin: 9, cartpoleMax: 12, cartpoleStd: 0.5, cartpoleBatched: 400,
  montecarlo: 100, montecarloMean: 10, montecarloMin: 9, montecarloMax: 12, montecarloStd: 0.5, montecarloBatched: 400,
  isMobile: false,
};

function isFullScan(text: string): boolean {
  const t = text.replace(/\s+/g, " ").trim().toUpperCase();
  return t.startsWith("SELECT") && t.includes("FROM BENCHMARK_RUNS") && !t.includes("LIMIT") && !t.includes("WHERE") && !t.includes("COUNT(");
}
function isCountScan(text: string): boolean {
  const t = text.replace(/\s+/g, " ").trim().toUpperCase();
  return t.startsWith("SELECT COUNT(") && t.includes("FROM BENCHMARK_RUNS");
}

async function postRow(overrides: Record<string, unknown>, ip: string) {
  const { POST } = await import("@/app/api/results/route");
  const req = new Request("http://test/api/results", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-forwarded-for": ip },
    body: JSON.stringify({ ...validSubmission, ...overrides }),
  });
  const res = await POST(req);
  if (res.status !== 200) throw new Error(`seed failed: ${res.status}`);
}

beforeAll(async () => {
  await import("@opennextjs/cloudflare");
  (globalThis as unknown as { caches: unknown }).caches = { default: fakeCache };
  // Deterministic fixture (independent of test order): 3 rows.
  // Scores: 100, 300, 200 => median 200. Rastrigin gps: 10, 30, 20 => median 20.
  // Other gps: 100, 100, 100 => median 100.
  // GPU A appears twice (scores 100,200 => median 150), GPU B once (300).
  await postRow({ gpuName: "GPU A", gpuVendor: "a", gpuArch: "x", score: 100, rastrigin: 10, rastriginMean: 100, rastriginMin: 90, rastriginMax: 110, rastriginStd: 1 }, "10.0.0.1");
  await postRow({ gpuName: "GPU B", gpuVendor: "b", gpuArch: "y", score: 300, rastrigin: 30, rastriginMean: 33.333, rastriginMin: 30, rastriginMax: 36, rastriginStd: 1 }, "10.0.0.2");
  await postRow({ gpuName: "GPU A", gpuVendor: "a", gpuArch: "x", score: 200, rastrigin: 20, rastriginMean: 50, rastriginMin: 45, rastriginMax: 55, rastriginStd: 1 }, "10.0.0.3");
});

beforeEach(() => {
  queryLog.length = 0;
  fakeCache.reset();
  setFailSelect(false);
});

describe("results feed read budget", () => {
  it("fixture is seeded (3 rows)", async () => {
    const count = sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number };
    expect(count.c).toBe(3);
  });

  it("default summary returns exact medians/top GPUs/recent shape (compatibility)", async () => {
    const { GET } = await import("@/app/api/results/route");
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBe(3);
    expect(body.averages.avg_score).toBe(200); // median of [100,300,200]
    expect(body.averages.avg_rastrigin).toBe(20); // median of [10,30,20]
    expect(body.averages.avg_nbody).toBe(100);
    expect(body.averages.avg_acrobot).toBe(100);
    expect(body.averages.avg_mountaincar).toBe(100);
    expect(body.averages.avg_cartpole).toBe(100);
    expect(body.averages.avg_montecarlo).toBe(100);
    expect(body.topGpus).toHaveLength(2);
    expect(body.topGpus[0].gpu_name).toBe("GPU B");
    expect(body.topGpus[0].avg_score).toBe(300);
    expect(body.topGpus[0].runs).toBe(1);
    expect(body.topGpus[1].gpu_name).toBe("GPU A");
    expect(body.topGpus[1].avg_score).toBe(150);
    expect(body.topGpus[1].runs).toBe(2);
    expect(Array.isArray(body.recent)).toBe(true);
    expect(body.recent).toHaveLength(3);
    expect(body.recent[0]).toHaveProperty("gpu_name");
    expect(body.recent[0]).toHaveProperty("score");
    expect(body.recent[0]).toHaveProperty("browser");
    expect(body.recent[0]).toHaveProperty("os");
    expect(body.recent[0]).toHaveProperty("created_at");
  });

  it("10 default summary polls do not repeat full-table scans after cache warm", async () => {
    const { GET } = await import("@/app/api/results/route");
    queryLog.length = 0;
    for (let i = 0; i < 10; i++) {
      const res = await GET(new Request("http://test/api/results"));
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.total).toBe(3);
    }
    const fullScans = queryLog.filter((q) => isFullScan(q.text));
    expect(fullScans.length).toBeLessThanOrEqual(1); // baseline was 10
  });

  it("recent feed polls do not run full-table aggregation/count per request (cache warm)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    const warm = await GET(new Request("http://test/api/results?recent=1"));
    expect(warm.status).toBe(200);
    const warmBody = await warm.json();
    expect(warmBody.total).toBe(3);
    expect(warmBody.recent).toHaveLength(3);

    queryLog.length = 0;
    for (let i = 0; i < 10; i++) {
      const res = await GET(new Request("http://test/api/results?recent=1"));
      expect(res.status).toBe(200);
      const body = await res.json();
      expect(body.total).toBe(3);
      expect(body.recent.length).toBeGreaterThan(0);
    }
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(0);
    expect(queryLog.filter((q) => isCountScan(q.text)).length).toBe(0);
    expect(queryLog.length).toBe(0);
  });

  it("cache miss computes once then caches; cache hit serves without DB", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    queryLog.length = 0;
    const first = await GET(new Request("http://test/api/results"));
    expect(first.status).toBe(200);
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(1);
    expect(fakeCache.puts).toBe(1);

    queryLog.length = 0;
    const second = await GET(new Request("http://test/api/results"));
    expect(second.status).toBe(200);
    expect(queryLog.length).toBe(0);
    const body = await second.json();
    expect(body.total).toBe(3);
    expect(body.averages.avg_score).toBe(200);
  });

  it("cache expiry causes a single recompute", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    await GET(new Request("http://test/api/results"));
    for (const entry of fakeCache.store.values()) entry.expiresAt = Date.now() - 1;
    queryLog.length = 0;
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(200);
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(1);
  });

  it("concurrent cold misses stampede (measured) but return correct data", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    queryLog.length = 0;
    // No in-isolate in-flight coalescing: all concurrent misses compute.
    // Cache API is per-data-center and best-effort, not a distributed lock.
    const results = await Promise.all(Array.from({ length: 5 }, () => GET(new Request("http://test/api/results?recent=1"))));
    const bodies = await Promise.all(results.map((r) => r.json()));
    for (const b of bodies) {
      expect(b.total).toBe(3);
      expect(b.recent).toHaveLength(3);
    }
    const fullScans = queryLog.filter((q) => isFullScan(q.text)).length;
    // Actual measured behavior: stampede = 5 computes (one per concurrent miss).
    expect(fullScans).toBe(5);
  });

  it("concurrent expired-cache polls also stampede (measured)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    await GET(new Request("http://test/api/results")); // warm
    for (const entry of fakeCache.store.values()) entry.expiresAt = Date.now() - 1;
    queryLog.length = 0;
    const results = await Promise.all(Array.from({ length: 4 }, () => GET(new Request("http://test/api/results"))));
    for (const r of results) expect((await r.json()).total).toBe(3);
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(4);
  });

  it("malformed cache entry is ignored and recomputed", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    // inject malformed cache entry
    fakeCache.store.set("https://gpubench.dev/api/results?__summary=1", {
      response: new Response("not json", { status: 200, headers: { "Content-Type": "application/json" } }),
      expiresAt: Date.now() + 60_000,
    });
    queryLog.length = 0;
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBe(3);
    expect(body.averages.avg_score).toBe(200);
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(1);
  });

  it("default error fallback is not cached (legacy contract preserved)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    setFailSelect(true);
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBe(0);
    expect(body.averages).toEqual({});
    expect(body.topGpus).toEqual([]);
    expect(body.recent).toEqual([]);
    expect(fakeCache.puts).toBe(0);
    setFailSelect(false);
  });

  it("recent=1 error does not fabricate total:0 (preserves last-good client value)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    setFailSelect(true);
    const res = await GET(new Request("http://test/api/results?recent=1"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.total).toBeUndefined(); // no lying zero
    expect(body.recent).toEqual([]);
    expect(fakeCache.puts).toBe(0);
    setFailSelect(false);
  });
});
