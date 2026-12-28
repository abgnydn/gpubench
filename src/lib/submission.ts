// Submission transport for a single benchmark run.
//
// Guarantees:
// - Exactly one POST per call; never retries (an ambiguous network failure
//   could otherwise create duplicate leaderboard rows).
// - Success is returned ONLY when the server responds HTTP 2xx with JSON
//   `{ ok: true }`. Non-2xx => rejected; thrown network error, unreadable JSON,
//   or 2xx without `{ok:true}` => uncertain (caller must not claim success).

export type SubmissionOutcome =
  | { status: "submitted"; id?: string }
  | { status: "rejected"; httpStatus: number; error?: string }
  | { status: "uncertain"; reason: "network" | "invalid-response" };

export async function submitRun(
  fetchImpl: typeof fetch,
  payload: unknown,
): Promise<SubmissionOutcome> {
  let res: Response;
  try {
    res = await fetchImpl("/api/results", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  } catch {
    return { status: "uncertain", reason: "network" };
  }

  if (!res.ok) {
    let error: string | undefined;
    try {
      const body: unknown = await res.json();
      if (typeof body === "object" && body !== null && typeof (body as { error?: unknown }).error === "string") {
        error = (body as { error: string }).error;
      }
    } catch {
      /* non-JSON error body */
    }
    return { status: "rejected", httpStatus: res.status, error };
  }

  let body: unknown;
  try {
    body = await res.json();
  } catch {
    return { status: "uncertain", reason: "invalid-response" };
  }
  if (typeof body === "object" && body !== null && (body as { ok?: unknown }).ok === true) {
    const id = typeof (body as { id?: unknown }).id === "string" ? (body as { id: string }).id : undefined;
    return { status: "submitted", id };
  }
  return { status: "uncertain", reason: "invalid-response" };
}
