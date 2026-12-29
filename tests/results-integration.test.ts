// @vitest-environment node
/**
 * Integration proof: #3 cache + comparability protocol filter + provenance
 * fields. Current-protocol filtering happens INSIDE the cached aggregate
 * computation; cache key v2 invalidates pre-filter mixed entries; POST
 * invalidates; history (total/recent/all rows) stays intact with bench_version.
 */
import { describe, it, expect, vi, beforeAll, beforeEach } from "vitest";

interface Entry { response: Response; expiresAt: number; }
class FakeCache {
  store = new Map<string, Entry>();
  puts = 0;
  matchCalls = 0;
  async match(req: Request | string): Promise<Response | undefined> {
    this.matchCalls++;
    const url = typeof req === "string" ? req : req.url;
    const e = this.store.get(url);
    if (!e) return undefined;
    if (Date.now() >= e.expiresAt) { this.store.delete(url); return undefined; }
    return e.response.clone();
  }
  async put(req: Request | string, res: Response): Promise<void> {
    this.puts++;
    const url = typeof req === "string" ? req : req.url;
    const ttl = Number(/(?:max-age|s-maxage)=(\d+)/.exec(res.headers.get("Cache-Control") ?? "")?.[1] ?? 0);
    this.store.set(url, { response: res.clone(), expiresAt: Date.now() + ttl * 1000 });
  }
  async delete(req: Request | string): Promise<boolean> {
    const url = typeof req === "string" ? req : req.url;
    return this.store.delete(url);
  }
  reset() { this.store.clear(); this.puts = 0; this.matchCalls = 0; }
}
const cache = new FakeCache();
const queryLog: string[] = [];

vi.mock("@opennextjs/cloudflare", async () => {
  const { DatabaseSync } = await import("node:sqlite");
  const sqlite = new DatabaseSync(":memory:");
  (globalThis as Record<string, unknown>)["__testSqlite"] = sqlite;
  class FakePrepared {
    private params: unknown[] = [];
    constructor(private text: string) {}
    bind(...v: unknown[]) { this.params = v; return this; }
    async all() {
      const stmt = sqlite.prepare(this.text);
      if (/^\s*(SELECT|PRAGMA|EXPLAIN)/i.test(this.text)) {
        queryLog.push(this.text.replace(/\s+/g, " ").trim());
        return { results: stmt.all(...(this.params as never[])) };
      }
      stmt.run(...(this.params as never[]));
      return { results: [] };
    }
  }
  return { getCloudflareContext: () => ({ env: { DB: { prepare: (q: string) => new FakePrepared(q) } } }) };
});
const sqlite = () => (globalThis as Record<string, unknown>)["__testSqlite"] as { prepare: (q: string) => { get: (...a: never[]) => Record<string, unknown> } };

const base = {
  gpuVendor: "testcorp", gpuArch: "arch-1", benchVersion: 2,
  rastrigin: 100, rastriginMean: 10, rastriginMin: 9, rastriginMax: 12, rastriginStd: 0.5, rastriginBatched: 400,
  nbody: 100, nbodyMean: 10, nbodyMin: 9, nbodyMax: 12, nbodyStd: 0.5, nbodyBatched: 400,
  acrobot: 100, acrobotMean: 10, acrobotMin: 9, acrobotMax: 12, acrobotStd: 0.5, acrobotBatched: 400,
  mountaincar: 100, mountaincarMean: 10, mountaincarMin: 9, mountaincarMax: 12, mountaincarStd: 0.5, mountaincarBatched: 400,
  cartpole: 100, cartpoleMean: 10, cartpoleMin: 9, cartpoleMax: 12, cartpoleStd: 0.5, cartpoleBatched: 400,
  montecarlo: 100, montecarloMean: 10, montecarloMin: 9, montecarloMax: 12, montecarloStd: 0.5, montecarloBatched: 400,
};
let ipCounter = 0;
async function postRaw(body: unknown) {
  const { POST } = await import("@/app/api/results/route");
  ipCounter++;
  return POST(new Request("http://test/api/results", {
    method: "POST",
    headers: { "Content-Type": "application/json", "x-forwarded-for": `10.4.${Math.floor(ipCounter / 200)}.${ipCounter % 200}` },
    body: JSON.stringify(body),
  }));
}
async function post(overrides: Record<string, unknown>) {
  const res = await postRaw({ ...base, ...overrides });
  expect(res.status).toBe(200);
}
function fullScans() {
  return queryLog.filter((q) => {
    const u = q.toUpperCase();
    return u.startsWith("SELECT") && u.includes("BENCHMARK_RUNS") && !u.includes("LIMIT") && !u.includes("WHERE") && !u.includes("COUNT(");
  }).length;
}
function dbSelects() {
  return queryLog.filter((q) => {
    const u = q.toUpperCase();
    return u.startsWith("SELECT") && u.includes("BENCHMARK_RUNS");
  }).length;
}

beforeAll(async () => {
  await import("@opennextjs/cloudflare");
  (globalThis as unknown as { caches: unknown }).caches = { default: cache };
  // Current protocol rows (v2): scores 100, 300; rastrigin 10, 30.
  await post({ gpuName: "Current GPU A", score: 100, rastrigin: 10, rastriginMean: 100, rastriginMin: 90, rastriginMax: 110 });
  await post({ gpuName: "Current GPU B", score: 300, rastrigin: 30, rastriginMean: 33.333, rastriginMin: 30, rastriginMax: 36 });
  // Legacy v1 row: 900k outlier must never contaminate current-protocol aggregates.
  await post({ gpuName: "Legacy GPU", score: 900000, benchVersion: 1, rastrigin: 100000, rastriginMean: 0.01, rastriginMin: 0.009, rastriginMax: 0.011 });
});

beforeEach(() => {
  queryLog.length = 0;
  cache.reset();
});

describe("integrated cache + protocol filter + provenance", () => {
  it("cold miss computes filtered aggregate once; old v1 cache key is ignored; history intact", async () => {
    // Pre-seed stale pre-filter cache entry under the old key version.
    cache.store.set("http://test/__cache/results-summary/v1", {
      response: new Response(JSON.stringify({ total: 3, averages: { avg_score: 300 }, topGpus: [{ gpu_name: "Legacy GPU" }], recent: [] }), { status: 200 }),
      expiresAt: Date.now() + 60_000,
    });
    const { GET } = await import("@/app/api/results/route");
    const res = await GET(new Request("http://test/api/results"));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(fullScans()).toBe(1);
    expect(dbSelects()).toBe(2);
    expect(body.total).toBe(3);
    expect(body.averages.avg_score).toBe(200); // median(100,300), legacy 900000 excluded
    expect(body.averages.avg_rastrigin).toBe(20);
    expect(body.topGpus.map((g: { gpu_name: string }) => g.gpu_name)).toEqual(["Current GPU B", "Current GPU A"]);
    expect(body.aggregatedProtocols).toEqual([2]);
    expect(body.currentProtocolVersion).toBe(2);
    expect(body.recent.map((r: { bench_version: number }) => r.bench_version).sort()).toEqual([1, 2, 2]);
    expect(cache.store.has("http://test/__cache/results-summary/v2")).toBe(true);
  });

  it("warm hit and ?recent=1 serve filtered cohort with zero DB queries", async () => {
    const { GET } = await import("@/app/api/results/route");
    await GET(new Request("http://test/api/results"));
    queryLog.length = 0;
    const warm = await (await GET(new Request("http://test/api/results"))).json();
    expect(warm.averages.avg_score).toBe(200);
    expect(warm.aggregatedProtocols).toEqual([2]);
    const recent = await (await GET(new Request("http://test/api/results?recent=1"))).json();
    expect(recent.total).toBe(3);
    expect(recent.recent).toHaveLength(3);
    expect(recent.recent.map((r: { bench_version: number }) => r.bench_version).sort()).toEqual([1, 2, 2]);
    expect(dbSelects()).toBe(0);
  });

  it("POST invalidates cache; new v2 row updates aggregates; legacy row stays history-only", async () => {
    const { GET } = await import("@/app/api/results/route");
    await GET(new Request("http://test/api/results"));
    queryLog.length = 0;
    // New current-protocol run
    await post({ gpuName: "Current GPU C", score: 500, rastrigin: 50, rastriginMean: 20, rastriginMin: 18, rastriginMax: 22 });
    queryLog.length = 0;
    const afterV2 = await (await GET(new Request("http://test/api/results?recent=1"))).json();
    expect(fullScans()).toBe(1); // invalidated => recompute
    expect(afterV2.total).toBe(4);
    expect(afterV2.recent.some((r: { gpu_name: string }) => r.gpu_name === "Current GPU C")).toBe(true);
    const full1 = await (await GET(new Request("http://test/api/results"))).json();
    expect(full1.averages.avg_score).toBe(300); // median(100,300,500)
    expect(full1.topGpus.map((g: { gpu_name: string }) => g.gpu_name)).not.toContain("Legacy GPU");
    expect(full1.aggregatedProtocols).toEqual([2]);

    // Another legacy v1 row invalidates but does not change current aggregate.
    await post({ gpuName: "Legacy GPU 2", score: 950000, benchVersion: 1, rastrigin: 100000, rastriginMean: 0.01, rastriginMin: 0.009, rastriginMax: 0.011 });
    queryLog.length = 0;
    const afterV1 = await (await GET(new Request("http://test/api/results"))).json();
    expect(fullScans()).toBe(1);
    expect(afterV1.total).toBe(5);
    expect(afterV1.averages.avg_score).toBe(300);
    expect(afterV1.topGpus.map((g: { gpu_name: string }) => g.gpu_name)).not.toContain("Legacy GPU 2");
    expect(afterV1.aggregatedProtocols).toEqual([2]);
    expect(afterV1.recent.filter((r: { bench_version: number }) => r.bench_version === 1)).toHaveLength(2);
  });

  it("malformed scores/implausible stats are rejected and never enter cohort", async () => {
    const before = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    const badScores: unknown[] = ["123", null, -1, 1_000_001, undefined];
    for (const score of badScores) {
      const body: Record<string, unknown> = { ...base, gpuName: "Bad GPU" };
      if (score === undefined) delete body["score"]; else body["score"] = score;
      const res = await postRaw(body);
      expect(res.status).toBe(400);
    }
    const implausible = await postRaw({ ...base, gpuName: "Bad Stats", score: 100, rastrigin: 100, rastriginMean: 999, rastriginMin: 9, rastriginMax: 12 });
    expect(implausible.status).toBe(400);
    const after = (sqlite().prepare("SELECT COUNT(*) AS c FROM benchmark_runs").get() as { c: number }).c;
    expect(after).toBe(before);
  });

  it("cache expiry recomputes filtered cohort once", async () => {
    const { GET } = await import("@/app/api/results/route");
    await GET(new Request("http://test/api/results"));
    for (const e of cache.store.values()) e.expiresAt = Date.now() - 1;
    queryLog.length = 0;
    const res = await GET(new Request("http://test/api/results"));
    const body = await res.json();
    expect(fullScans()).toBe(1);
    expect(body.averages.avg_score).toBe(300);
    expect(body.aggregatedProtocols).toEqual([2]);
  });

  it("?all=true keeps legacy history with bench_version for table/CSV provenance", async () => {
    const { GET } = await import("@/app/api/results/route");
    const res = await GET(new Request("http://test/api/results?all=true&sort=score&dir=desc"));
    const body = await res.json();
    expect(body.total).toBe(5);
    expect(body.rows).toHaveLength(5);
    expect(body.rows.map((r: { bench_version: number }) => r.bench_version).sort()).toEqual([1, 1, 2, 2, 2]);
    expect(body.rows.some((r: { gpu_name: string; bench_version: number }) => r.gpu_name === "Legacy GPU" && r.bench_version === 1)).toBe(true);
  });

  it("protocol provenance labels reflect actual filtered cohort", async () => {
    const { aggregateProtocolLabel, protocolBadge } = await import("@/lib/protocol-labels");
    const { GET } = await import("@/app/api/results/route");
    const body = await (await GET(new Request("http://test/api/results"))).json();
    expect(aggregateProtocolLabel(body.aggregatedProtocols, body.currentProtocolVersion))
      .toBe("Aggregates: protocol v2 (current)");
    const legacyRow = body.recent.find((r: { bench_version: number }) => r.bench_version === 1);
    const badge = protocolBadge(legacyRow.bench_version, body.currentProtocolVersion);
    expect(badge.text).toBe("v1");
    expect(badge.ariaLabel).toContain("legacy");
  });
});

import { COMPUTE_CSV_HEADER, computeCsvRows } from "@/lib/results-csv";
describe("CSV provenance statuses", () => {
  it("includes Protocol column with v1/v2 and explicit unknown when missing", () => {
    expect(COMPUTE_CSV_HEADER.split(",")[2]).toBe("Protocol");
    const rows = computeCsvRows([
      { gpu_name: "A", gpu_vendor: "v", bench_version: 2, score: 300, rastrigin_gps: 10, nbody_gps: null, acrobot_gps: null, mountaincar_gps: null, cartpole_gps: null, montecarlo_gps: null, browser: "Chrome 1", os: "macOS", is_mobile: false, created_at: "t1" },
      { gpu_name: "B", gpu_vendor: "v", bench_version: 1, score: 100, rastrigin_gps: 10, nbody_gps: null, acrobot_gps: null, mountaincar_gps: null, cartpole_gps: null, montecarlo_gps: null, browser: "Safari", os: "iOS", is_mobile: true, created_at: "t2" },
      { gpu_name: "C", gpu_vendor: "v", score: 50, rastrigin_gps: null, nbody_gps: null, acrobot_gps: null, mountaincar_gps: null, cartpole_gps: null, montecarlo_gps: null, browser: "Firefox", os: "Linux", is_mobile: false, created_at: "t3" },
    ], (b) => b.split(" ")[0] ?? b);
    expect(rows[0]).toContain('"2"');
    expect(rows[1]).toContain('"1"');
    expect(rows[2]).toContain('"unknown"');
  });
});
