// CSV export helpers for /results. Keep protocol provenance explicit in the
// exported data: unknown versions are labeled "unknown", never inferred.

export interface ComputeCsvRow {
  gpu_name: string;
  gpu_vendor: string;
  bench_version?: number | null;
  score: number;
  rastrigin_gps: number | null;
  nbody_gps: number | null;
  acrobot_gps: number | null;
  mountaincar_gps: number | null;
  cartpole_gps: number | null;
  montecarlo_gps: number | null;
  browser: string;
  os: string;
  is_mobile: boolean;
  created_at: string;
}

export const COMPUTE_CSV_HEADER =
  "GPU,Vendor,Protocol,Score,Rastrigin,N-Body,Acrobot,MountainCar,CartPole,MonteCarlo,Browser,OS,Mobile,Timestamp";

export function computeCsvRows(rows: ComputeCsvRow[], shortBrowser: (raw: string) => string): string[] {
  return rows.map((r) => {
    const protocol = typeof r.bench_version === "number" && Number.isFinite(r.bench_version)
      ? r.bench_version
      : "unknown";
    return [
      r.gpu_name, r.gpu_vendor, protocol, r.score,
      r.rastrigin_gps, r.nbody_gps, r.acrobot_gps, r.mountaincar_gps, r.cartpole_gps, r.montecarlo_gps,
      shortBrowser(r.browser), r.os, r.is_mobile, r.created_at,
    ].map((v) => `"${v ?? ""}"`).join(",");
  });
}
