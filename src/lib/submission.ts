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
  | { status: "rejected"; httpStatus: number; error: string }
  | {
      status: "uncertain";
      reason: "network" | "invalid-response" | "unexpected-http";
      httpStatus?: number;
    };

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

  // Only the route's known pre-insert application rejections are definitive:
  // exact HTTP 400/429 with the JSON `{error: string}` contract. A 5xx/408 or
  // gateway/edge response can arrive AFTER the DB insert committed, so those
  // (and unexpected 4xx/redirect/non-JSON) are ambiguous -> uncertain, never
  // "rejected" or retried automatically.
  if (res.status === 400 || res.status === 429) {
    try {
      const body: unknown = await res.json();
      if (typeof body === "object" && body !== null && typeof (body as { error?: unknown }).error === "string") {
        return { status: "rejected", httpStatus: res.status, error: (body as { error: string }).error };
      }
    } catch {
      /* fall through: non-JSON 400/429 not provably the route contract */
    }
    return { status: "uncertain", reason: "unexpected-http", httpStatus: res.status };
  }
  if (!res.ok) {
    return { status: "uncertain", reason: "unexpected-http", httpStatus: res.status };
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
