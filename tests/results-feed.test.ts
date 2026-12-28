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
  failMatch = false;
  failPut = false;
  failDelete = false;
  async match(request: Request | string): Promise<Response | undefined> {
    if (this.failMatch) throw new Error("cache match failed");
    const url = typeof request === "string" ? request : request.url;
    const entry = this.store.get(url);
    if (!entry) return undefined;
    if (Date.now() >= entry.expiresAt) { this.store.delete(url); return undefined; }
    return entry.response.clone();
  }
  async put(request: Request | string, response: Response): Promise<void> {
    if (this.failPut) throw new Error("cache put failed");
    this.puts++;
    const url = typeof request === "string" ? request : request.url;
    const cc = response.headers.get("Cache-Control") ?? "";
    const m = /(?:s-maxage|max-age)=(\d+)/.exec(cc);
    const ttl = m ? Number(m[1]) : 0;
    this.store.set(url, { response: response.clone(), expiresAt: Date.now() + ttl * 1000 });
  }
  async delete(request: Request | string): Promise<boolean> {
    if (this.failDelete) throw new Error("cache delete failed");
    const url = typeof request === "string" ? request : request.url;
    return this.store.delete(url);
  }
  reset() { this.store.clear(); this.puts = 0; this.failMatch = false; this.failPut = false; this.failDelete = false; }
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

  it("concurrent cold misses may stampede without coalescing (measured) but return correct data", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    queryLog.length = 0;
    // No in-isolate in-flight coalescing. Cache API is per-data-center and best-effort.
    // Real workerd local smoke (fresh cache) observed 1 compute for 5 concurrent requests;
    // this fake-cache harness observes per-miss compute because match/put are instant.
    const results = await Promise.all(Array.from({ length: 5 }, () => GET(new Request("http://test/api/results?recent=1"))));
    const bodies = await Promise.all(results.map((r) => r.json()));
    for (const b of bodies) {
      expect(b.total).toBe(3);
      expect(b.recent).toHaveLength(3);
    }
    const fullScans = queryLog.filter((q) => isFullScan(q.text)).length;
    // Bound: at least one compute happened; no more than one per request.
    expect(fullScans).toBeGreaterThanOrEqual(1);
    expect(fullScans).toBeLessThanOrEqual(5);
  });

  it("concurrent expired-cache polls may stampede (measured, bounded)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    await GET(new Request("http://test/api/results")); // warm
    for (const entry of fakeCache.store.values()) entry.expiresAt = Date.now() - 1;
    queryLog.length = 0;
    const results = await Promise.all(Array.from({ length: 4 }, () => GET(new Request("http://test/api/results"))));
    for (const r of results) expect((await r.json()).total).toBe(3);
    const fullScans = queryLog.filter((q) => isFullScan(q.text)).length;
    expect(fullScans).toBeGreaterThanOrEqual(1);
    expect(fullScans).toBeLessThanOrEqual(4);
  });

  it("malformed cache entry is ignored and recomputed", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    // inject malformed cache entry
    fakeCache.store.set("http://test/__cache/results-summary/v2", {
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

  it("default read failure returns truthful 503 error and is not cached", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    setFailSelect(true);
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(503);
    expect(res.headers.get("Cache-Control")).toContain("no-store");
    const body = await res.json();
    expect(body.error).toBe("Results unavailable");
    expect(body.total).toBeUndefined(); // no fake empty success
    expect(fakeCache.puts).toBe(0);
    setFailSelect(false);
  });

  it("cache namespace is deployment-scoped (no cross-origin/prod cache reuse)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    fakeCache.store.set("https://gpubench.dev/api/results?__summary=1", {
      response: new Response(JSON.stringify({ total: 999, averages: {}, topGpus: [], recent: [] }), { status: 200 }),
      expiresAt: Date.now() + 60_000,
    });
    queryLog.length = 0;
    const res = await GET(new Request("http://test/api/results"));
    const body = await res.json();
    expect(body.total).toBe(3); // must ignore prod-keyed entry
    expect(queryLog.filter((q) => isFullScan(q.text)).length).toBe(1);
  });

  it("POST invalidates the deployment summary cache so new runs appear immediately", async () => {
    const { GET, POST } = await import("@/app/api/results/route");
    fakeCache.reset();
    const before = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    const first = await (await GET(new Request("http://test/api/results"))).json();
    expect(first.total).toBe(before);
    await POST(new Request("http://test/api/results", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-forwarded-for": "10.0.0.99" },
      body: JSON.stringify({ ...validSubmission, gpuName: "GPU C", score: 400 }),
    }));
    const second = await (await GET(new Request("http://test/api/results"))).json();
    expect(second.total).toBe(before + 1);
    const third = await (await GET(new Request("http://test/api/results?recent=1"))).json();
    expect(third.total).toBe(before + 1);
  });

  it("cache key includes port/origin (local previews on different ports never share entries)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    // Give another localhost port a poisoned entry; this deployment must ignore it.
    fakeCache.store.set("http://localhost:3001/__cache/results-summary/v2", {
      response: new Response(JSON.stringify({ total: 999, averages: {}, topGpus: [], recent: [] }), { status: 200 }),
      expiresAt: Date.now() + 60_000,
    });
    const rows = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    const res = await GET(new Request("http://localhost:3000/api/results"));
    const body = await res.json();
    expect(body.total).toBe(rows);
    // Warm on 3000; 3001 still isolated and does not read 3000's entry.
    queryLog.length = 0;
    const warm = await GET(new Request("http://localhost:3000/api/results?recent=1"));
    expect((await warm.json()).total).toBe(rows);
    expect(queryLog.length).toBe(0);
  });

  it("rejected POST does not invalidate a valid cached summary", async () => {
    const { GET, POST } = await import("@/app/api/results/route");
    fakeCache.reset();
    await GET(new Request("http://test/api/results"));
    fakeCache.puts = 0;
    const rows = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    const bad = await POST(new Request("http://test/api/results", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-forwarded-for": "10.0.0.100" },
      body: JSON.stringify({ gpuName: "Bad GPU", score: -5 }), // invalid score
    }));
    expect(bad.status).toBe(400);
    queryLog.length = 0;
    const res = await GET(new Request("http://test/api/results"));
    expect((await res.json()).total).toBe(rows);
    expect(queryLog.length).toBe(0); // cache still hit, no recompute
    expect(fakeCache.puts).toBe(0);
  });

  it("cache match/put failures fall back to compute and cache.delete failure does not break POST", async () => {
    const { GET, POST } = await import("@/app/api/results/route");
    fakeCache.reset();
    const rows = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    fakeCache.failMatch = true;
    fakeCache.failPut = true;
    const r1 = await GET(new Request("http://test/api/results"));
    expect(r1.status).toBe(200);
    expect((await r1.json()).total).toBe(rows);

    fakeCache.failMatch = false;
    fakeCache.failPut = false;
    fakeCache.failDelete = true;
    const post = await POST(new Request("http://test/api/results", {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-forwarded-for": "10.0.0.101" },
      body: JSON.stringify({ ...validSubmission, gpuName: "GPU D", score: 250 }),
    }));
    expect(post.status).toBe(200);
    expect((await post.json()).ok).toBe(true);
  });

  it("recent=1 error is a truthful 503 (no fake total:0; client keeps last-good values)", async () => {
    const { GET } = await import("@/app/api/results/route");
    fakeCache.reset();
    setFailSelect(true);
    const res = await GET(new Request("http://test/api/results?recent=1"));
    expect(res.status).toBe(503);
    expect(res.headers.get("Cache-Control")).toContain("no-store");
    const body = await res.json();
    expect(body.error).toBe("Results unavailable");
    expect(body.total).toBeUndefined(); // no lying zero
    expect(fakeCache.puts).toBe(0);
    setFailSelect(false);
  });
});
