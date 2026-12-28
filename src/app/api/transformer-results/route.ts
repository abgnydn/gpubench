import { sql } from "@/lib/db";
import { NextResponse } from "next/server";
import { createRateLimiter, getClientIp, median, num, parsePagination, parseUA, roundTo, str, truthyFlag } from "@/lib/api-utils";

const isRateLimited = createRateLimiter(10);

export async function POST(request: Request) {
  try {
    if (isRateLimited(getClientIp(request))) {
      return NextResponse.json({ error: "Too many requests" }, { status: 429 });
    }

    const body = await request.json() as Record<string, unknown>;
    const gpuName = str(body["gpuName"]);
    if (!gpuName) {
      return NextResponse.json({ error: "Invalid" }, { status: 400 });
    }

    const ua = request.headers.get("user-agent") ?? "";
    const { browser, os } = parseUA(ua);
    const id = crypto.randomUUID();

    await sql`
      INSERT INTO transformer_runs (
        id, gpu_name, gpu_vendor, gpu_arch, browser, os,
        config, layers, d_model, dispatches,
        unfused_ms, unfused_batched_ms, fused_1t_ms, parallel_ms,
        speedup_1t, speedup_parallel, speedup_batched, equiv_max_diff,
        tokens_per_sec, screen_width, screen_height, is_mobile
      ) VALUES (
        ${id}, ${gpuName}, ${str(body["gpuVendor"])}, ${str(body["gpuArch"])},
        ${browser}, ${os},
        ${str(body["config"])}, ${num(body["layers"])}, ${num(body["dModel"])},
        ${num(body["dispatches"])},
        ${num(body["unfusedMs"])}, ${num(body["unfusedBatchedMs"])},
        ${num(body["fused1tMs"])}, ${num(body["parallelMs"])},
        ${num(body["speedup1t"])}, ${num(body["speedupParallel"])},
        ${num(body["speedupBatched"])}, ${num(body["equivMaxDiff"])},
        ${num(body["tokensPerSec"])},
        ${num(body["screenWidth"]) ?? 0}, ${num(body["screenHeight"]) ?? 0},
        ${body["isMobile"] === true}
      )
    `;

    return NextResponse.json({ ok: true, id });
  } catch (err) {
    console.error("Failed to save:", err);
    return NextResponse.json({ error: "Failed to save" }, { status: 500 });
  }
}

function bucketVendor(name: string, vendor: string): string {
  const n = (name || "").toLowerCase();
  const v = (vendor || "").toLowerCase();
  if (n.includes("apple") || v.includes("apple")) return "Apple Silicon";
  if (n.includes("adreno") || v.includes("qualcomm")) return "Qualcomm Adreno";
  if (n.includes("mali") || v.includes("arm")) return "ARM Mali";
  if (n.includes("nvidia") || n.includes("rtx") || n.includes("geforce") || v.includes("nvidia")) return "NVIDIA";
  if (n.includes("radeon") || n.includes("amd") || v.includes("amd")) return "AMD";
  if (n.includes("intel") || v.includes("intel")) return "Intel";
  return "Other";
}

export async function GET(request: Request) {
  try {
    const { searchParams } = new URL(request.url);
    const all = searchParams.get("all") === "true";

    if (all) {
      const limit = 100;
      const pagination = parsePagination(searchParams.get("page"), limit);
      if (!pagination) {
        return NextResponse.json({ error: "Invalid page" }, { status: 400 });
      }
      const { page, offset } = pagination;

      const ALLOWED_SORT = new Set([
        "created_at", "gpu_name", "config", "d_model", "layers",
        "unfused_ms", "fused_1t_ms", "parallel_ms",
        "speedup_1t", "speedup_parallel", "tokens_per_sec",
      ]);
      const sortParam = searchParams.get("sort") ?? "created_at";
      const sortCol = ALLOWED_SORT.has(sortParam) ? sortParam : "created_at";
      const sortDir = searchParams.get("dir") === "asc" ? "ASC" : "DESC";

      const totalResult = await sql`SELECT COUNT(*) as count FROM transformer_runs`;
      const total = Number(totalResult.rows[0]?.["count"] ?? 0);

      const rows = await sql.query(
        `SELECT gpu_name, gpu_vendor, gpu_arch, config, layers, d_model, dispatches,
                unfused_ms, unfused_batched_ms, fused_1t_ms, parallel_ms,
                speedup_1t, speedup_parallel, speedup_batched, equiv_max_diff,
                tokens_per_sec, browser, os, is_mobile, created_at
         FROM transformer_runs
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

    const totalResult = await sql`SELECT COUNT(*) as count FROM transformer_runs`;
    const total = Number(totalResult.rows[0]?.["count"] ?? 0);

    // Aggregate via MEDIAN (not mean) and filter Safari measurement
    // artifacts (speedups > 1000× come from the unfused baseline stalling
    // on Safari's WebGPU, not actual device performance — they are real
    // numbers that describe the wrong thing). Field names `avg_speedup` /
    // `avgSpeedup` kept for API back-compat but values are medians.
    // D1/SQLite has no percentile_cont, so aggregation happens in JS below.
    const allRows = await sql`
      SELECT gpu_name, gpu_vendor, speedup_parallel, tokens_per_sec, is_mobile, browser
      FROM transformer_runs
      WHERE speedup_parallel BETWEEN 1 AND 1000
    `;

    const byVendor: Record<string, { speedups: number[]; peak: number }> = {};
    const byGpu = new Map<string, number[]>();
    let mobileCount = 0;
    let tpsSum = 0;
    let tpsCount = 0;
    let tpsPeak = 0;
    const browserCounts: Record<string, number> = {};

    for (const row of allRows.rows) {
      const speedup = Number(row["speedup_parallel"] ?? 0);
      const tps = Number(row["tokens_per_sec"] ?? 0);
      const gpuName = String(row["gpu_name"] ?? "");
      const bucket = bucketVendor(gpuName, String(row["gpu_vendor"] ?? ""));
      if (!byVendor[bucket]) byVendor[bucket] = { speedups: [], peak: 0 };
      byVendor[bucket].speedups.push(speedup);
      if (speedup > byVendor[bucket].peak) byVendor[bucket].peak = speedup;
      byGpu.set(gpuName, [...(byGpu.get(gpuName) ?? []), speedup]);
      // D1 stores booleans as 0/1 (the old `=== true` check silently
      // undercounted mobile as zero)
      if (truthyFlag(row["is_mobile"])) mobileCount++;
      if (Number.isFinite(tps) && tps > 0) {
        tpsSum += tps;
        tpsCount++;
        if (tps > tpsPeak) tpsPeak = tps;
      }
      const browser = String(row["browser"] ?? "Unknown").split(" ")[0] ?? "Unknown";
      browserCounts[browser] = (browserCounts[browser] ?? 0) + 1;
    }

    const vendorAggregates = Object.entries(byVendor)
      .map(([name, v]) => ({
        name,
        runs: v.speedups.length,
        avgSpeedup: Math.round(median(v.speedups) ?? 0),  // field name kept for back-compat; values are medians
        peakSpeedup: Math.round(v.peak),
      }))
      .sort((a, b) => b.avgSpeedup - a.avgSpeedup);

    const topGpus = [...byGpu.entries()]
      .map(([gpu_name, speedups]) => ({
        gpu_name,
        runs: speedups.length,
        avg_speedup: roundTo(median(speedups), 1),
      }))
      .sort((a, b) => (b.avg_speedup ?? 0) - (a.avg_speedup ?? 0))
      .slice(0, 10);

    const response = NextResponse.json({
      total,
      topGpus,
      vendors: vendorAggregates,
      mobile: {
        runs: mobileCount,
        avgTokensPerSec: tpsCount ? Math.round(tpsSum / tpsCount) : 0,
        peakTokensPerSec: Math.round(tpsPeak),
      },
      browsers: browserCounts,
    });
    response.headers.set("Cache-Control", "public, s-maxage=30, stale-while-revalidate=60");
    response.headers.set("Access-Control-Allow-Origin", "*");
    response.headers.set("Access-Control-Allow-Methods", "GET, OPTIONS");
    return response;
  } catch (err) {
    console.error("[api/transformer-results] GET failed:", err);
    const fallback = NextResponse.json({
      total: 0,
      topGpus: [],
      vendors: [],
      mobile: { runs: 0, avgTokensPerSec: 0, peakTokensPerSec: 0 },
      browsers: {},
    });
    fallback.headers.set("Access-Control-Allow-Origin", "*");
    return fallback;
  }
}

export async function OPTIONS() {
  const response = new NextResponse(null, { status: 204 });
  response.headers.set("Access-Control-Allow-Origin", "*");
  response.headers.set("Access-Control-Allow-Methods", "GET, OPTIONS");
  response.headers.set("Access-Control-Allow-Headers", "Content-Type");
  return response;
}
