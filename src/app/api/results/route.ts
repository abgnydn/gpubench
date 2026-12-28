import { sql } from "@/lib/db";
import { NextResponse } from "next/server";
import { bool, createRateLimiter, getClientIp, median, num, parseUA, roundTo, str, timingStatsPlausible } from "@/lib/api-utils";

const isRateLimited = createRateLimiter(10);

const BENCH_KEYS = ["rastrigin", "nbody", "acrobot", "mountaincar", "cartpole", "montecarlo"] as const;

type SummaryPayload = {
  total: number;
  averages: Record<string, number | null>;
  topGpus: Array<{ gpu_name: unknown; gpu_vendor: unknown; gpu_arch: unknown; runs: number; avg_score: number | null }>;
  recent: Record<string, unknown>[];
};

// Fixed canonical key (no user input) so cache entries are bounded per data center.
const SUMMARY_CACHE_URL = "https://gpubench.dev/api/results?__summary=1";
const SUMMARY_TTL_S = 60;

function getDefaultCache(): Cache | null {
  try {
    return (globalThis as unknown as { caches?: { default?: Cache } }).caches?.default ?? null;
  } catch {
    return null;
  }
}

function isSummaryPayload(v: unknown): v is SummaryPayload {
  if (typeof v !== "object" || v === null) return false;
  const o = v as Record<string, unknown>;
  return typeof o["total"] === "number" && Array.isArray(o["recent"]) && Array.isArray(o["topGpus"]) && typeof o["averages"] === "object" && o["averages"] !== null;
}

async function readSummaryCache(): Promise<SummaryPayload | null> {
  try {
    const cache = getDefaultCache();
    if (!cache) return null;
    const hit = await cache.match(new Request(SUMMARY_CACHE_URL));
    if (!hit) return null;
    const parsed: unknown = await hit.json();
    return isSummaryPayload(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

async function writeSummaryCache(payload: SummaryPayload): Promise<void> {
  try {
    const cache = getDefaultCache();
    if (!cache) return;
    // Cache API put/match does not support stale-while-revalidate; use s-maxage only.
    const res = new Response(JSON.stringify(payload), {
      status: 200,
      headers: {
        "Content-Type": "application/json",
        "Cache-Control": `public, max-age=${SUMMARY_TTL_S}`,
      },
    });
    await cache.put(new Request(SUMMARY_CACHE_URL), res);
  } catch {
    // Cache write failure must not break the response.
  }
}

async function computeSummary(): Promise<SummaryPayload> {
  // Aggregations use MEDIAN, not mean. Means in this dataset are
  // right-skewed by a long tail of high-end devices (e.g., Acrobot mean
  // 105 vs median 40 — 2.6× skew). Medians describe the typical device
  // experience. JSON field names retain the `avg_` prefix for back-compat
  // with the frontend; rename pending. D1/SQLite has no percentile_cont,
  // so medians are computed in JS from one scan (dataset is ~1k rows).
  const allRuns = await sql`
    SELECT gpu_name, gpu_vendor, gpu_arch, score,
           rastrigin_gps, nbody_gps, acrobot_gps, mountaincar_gps, cartpole_gps, montecarlo_gps
    FROM benchmark_runs
  `;
  const runs = allRuns.rows;
  const total = runs.length;

  const medOf = (col: string, digits: number) =>
    roundTo(median(runs.map((r) => r[col])), digits);

  const averages = {
    avg_rastrigin: medOf("rastrigin_gps", 1),
    avg_nbody: medOf("nbody_gps", 1),
    avg_acrobot: medOf("acrobot_gps", 1),
    avg_mountaincar: medOf("mountaincar_gps", 1),
    avg_cartpole: medOf("cartpole_gps", 1),
    avg_montecarlo: medOf("montecarlo_gps", 1),
    avg_score: medOf("score", 0),
  };

  const gpuGroups = new Map<string, { gpu_name: unknown; gpu_vendor: unknown; gpu_arch: unknown; scores: unknown[] }>();
  for (const r of runs) {
    const key = `${r["gpu_name"]}|${r["gpu_vendor"]}|${r["gpu_arch"]}`;
    let g = gpuGroups.get(key);
    if (!g) {
      g = { gpu_name: r["gpu_name"], gpu_vendor: r["gpu_vendor"], gpu_arch: r["gpu_arch"], scores: [] };
      gpuGroups.set(key, g);
    }
    g.scores.push(r["score"]);
  }
  const topGpus = [...gpuGroups.values()]
    .map((g) => ({
      gpu_name: g.gpu_name,
      gpu_vendor: g.gpu_vendor,
      gpu_arch: g.gpu_arch,
      runs: g.scores.length,
      avg_score: roundTo(median(g.scores), 0),
    }))
    .sort((a, b) => (b.avg_score ?? 0) - (a.avg_score ?? 0))
    .slice(0, 10);

  const recentResult = await sql`
    SELECT gpu_name, score, browser, os, backend, is_mobile, created_at
    FROM benchmark_runs
    ORDER BY created_at DESC
    LIMIT 20
  `;

  return { total, averages, topGpus, recent: recentResult.rows };
}

async function getSummary(): Promise<SummaryPayload> {
  const cached = await readSummaryCache();
  if (cached) return cached;
  const summary = await computeSummary();
  // Only cache successful computations (computeSummary throws on DB error).
  await writeSummaryCache(summary);
  return summary;
}

function jsonResponse(body: unknown, maxAge = SUMMARY_TTL_S): NextResponse {
  const response = NextResponse.json(body);
  response.headers.set("Cache-Control", `public, s-maxage=${maxAge}, stale-while-revalidate=120`);
  response.headers.set("Access-Control-Allow-Origin", "*");
  return response;
}

export async function POST(request: Request) {
  try {
    if (isRateLimited(getClientIp(request))) {
      return NextResponse.json({ error: "Too many requests" }, { status: 429 });
    }

    const body = await request.json() as Record<string, unknown>;
    if (typeof body !== "object" || body === null) {
      return NextResponse.json({ error: "Invalid" }, { status: 400 });
    }

    const gpuName = str(body["gpuName"]);
    const gpuVendor = str(body["gpuVendor"]);
    const gpuArch = str(body["gpuArch"]);
    const score = num(body["score"]);
    if (!gpuName || score === null || score < 0 || score > 1_000_000) {
      return NextResponse.json({ error: "Invalid submission" }, { status: 400 });
    }

    // Per-benchmark internal consistency — the endpoint is unauthenticated,
    // so structurally impossible stats are rejected instead of stored.
    for (const key of BENCH_KEYS) {
      const plausible = timingStatsPlausible({
        gps: num(body[key]),
        mean: num(body[`${key}Mean`]),
        min: num(body[`${key}Min`]),
        max: num(body[`${key}Max`]),
        std: num(body[`${key}Std`]),
      });
      if (!plausible) {
        return NextResponse.json({ error: "Implausible submission" }, { status: 400 });
      }
      const batched = num(body[`${key}Batched`]);
      if (batched !== null && (batched <= 0 || batched > 10_000_000)) {
        return NextResponse.json({ error: "Implausible submission" }, { status: 400 });
      }
    }

    const ua = request.headers.get("user-agent") ?? "";
    const { browser, os } = parseUA(ua);
    const id = crypto.randomUUID();

    await sql`
      INSERT INTO benchmark_runs (
        id, gpu_name, gpu_vendor, gpu_arch, max_buffer, features, browser, os,
        parallel_gps, sequential_gps, matrix_gps, score, bench_version,
        rastrigin_gps, nbody_gps, acrobot_gps, mountaincar_gps, cartpole_gps, montecarlo_gps,
        rastrigin_batched_gps, nbody_batched_gps, acrobot_batched_gps,
        mountaincar_batched_gps, cartpole_batched_gps, montecarlo_batched_gps,
        max_workgroup_x, max_workgroup_y, max_workgroup_z, max_invocations,
        backend, device_pixel_ratio, screen_width, screen_height, is_mobile,
        rastrigin_mean, rastrigin_min, rastrigin_max, rastrigin_std,
        nbody_mean, nbody_min, nbody_max, nbody_std,
        acrobot_mean, acrobot_min, acrobot_max, acrobot_std,
        mountaincar_mean, mountaincar_min, mountaincar_max, mountaincar_std,
        cartpole_mean, cartpole_min, cartpole_max, cartpole_std,
        montecarlo_mean, montecarlo_min, montecarlo_max, montecarlo_std
      ) VALUES (
        ${id}, ${gpuName}, ${gpuVendor}, ${gpuArch},
        ${num(body["maxBuffer"]) ?? 0}, ${num(body["features"]) ?? 0},
        ${browser}, ${os},
        ${num(body["parallel"])}, ${num(body["sequential"])}, ${num(body["matrix"])}, ${score},
        ${num(body["benchVersion"]) ?? 1},
        ${num(body["rastrigin"])}, ${num(body["nbody"])}, ${num(body["acrobot"])},
        ${num(body["mountaincar"])}, ${num(body["cartpole"])}, ${num(body["montecarlo"])},
        ${num(body["rastriginBatched"])}, ${num(body["nbodyBatched"])}, ${num(body["acrobotBatched"])},
        ${num(body["mountaincarBatched"])}, ${num(body["cartpoleBatched"])}, ${num(body["montecarloBatched"])},
        ${num(body["maxWorkgroupX"]) ?? 0}, ${num(body["maxWorkgroupY"]) ?? 0},
        ${num(body["maxWorkgroupZ"]) ?? 0}, ${num(body["maxInvocations"]) ?? 0},
        ${str(body["backend"])}, ${num(body["devicePixelRatio"]) ?? 1},
        ${num(body["screenWidth"]) ?? 0}, ${num(body["screenHeight"]) ?? 0},
        ${bool(body["isMobile"])},
        ${num(body["rastriginMean"])}, ${num(body["rastriginMin"])}, ${num(body["rastriginMax"])}, ${num(body["rastriginStd"])},
        ${num(body["nbodyMean"])}, ${num(body["nbodyMin"])}, ${num(body["nbodyMax"])}, ${num(body["nbodyStd"])},
        ${num(body["acrobotMean"])}, ${num(body["acrobotMin"])}, ${num(body["acrobotMax"])}, ${num(body["acrobotStd"])},
        ${num(body["mountaincarMean"])}, ${num(body["mountaincarMin"])}, ${num(body["mountaincarMax"])}, ${num(body["mountaincarStd"])},
        ${num(body["cartpoleMean"])}, ${num(body["cartpoleMin"])}, ${num(body["cartpoleMax"])}, ${num(body["cartpoleStd"])},
        ${num(body["montecarloMean"])}, ${num(body["montecarloMin"])}, ${num(body["montecarloMax"])}, ${num(body["montecarloStd"])}
      )
    `;

    return NextResponse.json({ ok: true, id });
  } catch (err) {
    console.error("Failed to save:", err);
    return NextResponse.json({ error: "Failed to save" }, { status: 500 });
  }
}

export async function GET(request: Request) {
  try {
    const { searchParams } = new URL(request.url);
    const all = searchParams.get("all") === "true";

    if (all) {
      const page = Math.max(1, Number(searchParams.get("page") ?? 1));
      const limit = 100;
      const offset = (page - 1) * limit;

      const ALLOWED_SORT = new Set([
        "created_at", "score", "gpu_name", "gpu_vendor",
        "rastrigin_gps", "nbody_gps", "acrobot_gps", "mountaincar_gps", "cartpole_gps", "montecarlo_gps",
      ]);
      const sortParam = searchParams.get("sort") ?? "created_at";
      const sortCol = ALLOWED_SORT.has(sortParam) ? sortParam : "created_at";
      const sortDir = searchParams.get("dir") === "asc" ? "ASC" : "DESC";

      const totalResult = await sql`SELECT COUNT(*) as count FROM benchmark_runs`;
      const total = Number(totalResult.rows[0]?.["count"] ?? 0);

      const rows = await sql.query(
        `SELECT gpu_name, gpu_vendor, gpu_arch, score,
                rastrigin_gps, nbody_gps, acrobot_gps, mountaincar_gps, cartpole_gps, montecarlo_gps,
                browser, os, is_mobile, created_at
         FROM benchmark_runs
         ORDER BY ${sortCol} ${sortDir} NULLS LAST
         LIMIT $1 OFFSET $2`,
        [limit, offset],
      );

      const response = NextResponse.json({
        total,
        page,
        totalPages: Math.ceil(total / limit),
        rows: rows.rows,
      });
      response.headers.set("Cache-Control", "public, s-maxage=30, stale-while-revalidate=60");
      response.headers.set("Access-Control-Allow-Origin", "*");
      return response;
    }

    const recentOnly = searchParams.get("recent") === "1";
    const summary = await getSummary();

    if (recentOnly) {
      // Lightweight feed: total + recent only. The full summary is served from
      // Cache API (bounded TTL, per data center) so polls do not trigger a full
      // table scan or COUNT(*) on every request.
      return jsonResponse({
        total: summary.total,
        recent: summary.recent.slice(0, 10),
      });
    }

    return jsonResponse(summary);
  } catch (err) {
    console.error("[api/results] GET failed:", err);
    const recentOnly = new URL(request.url).searchParams.get("recent") === "1";
    if (recentOnly) {
      // New feed endpoint: do not fabricate total:0 (would overwrite a real count).
      return NextResponse.json({ recent: [] });
    }
    return NextResponse.json({ total: 0, averages: {}, topGpus: [], recent: [] });
  }
}
