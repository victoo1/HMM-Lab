// Typed API client with request IDs and structured errors (SPEC.md section 10).

export interface FieldError {
  loc: string[];
  msg: string;
}

export class ApiError extends Error {
  status: number;
  code: string;
  fields: FieldError[];
  requestId: string;
  constructor(status: number, code: string, message: string, fields: FieldError[], requestId: string) {
    super(message);
    this.status = status;
    this.code = code;
    this.fields = fields;
    this.requestId = requestId;
  }
}

let counter = 0;
export function newRequestId(): string {
  counter += 1;
  const rand = Math.random().toString(36).slice(2, 8);
  return `r${Date.now().toString(36)}-${counter}-${rand}`;
}

export interface Envelope {
  request_id: string;
}

export async function apiFetch<T>(
  path: string,
  init: { method?: "GET" | "POST"; body?: unknown; signal?: AbortSignal; requestId?: string } = {},
): Promise<T & Envelope> {
  const requestId = init.requestId ?? newRequestId();
  let resp: Response;
  try {
    resp = await fetch(path, {
      method: init.method ?? (init.body === undefined ? "GET" : "POST"),
      headers: { "content-type": "application/json", "x-request-id": requestId },
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
      signal: init.signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") throw err;
    throw new ApiError(0, "network_error", "Could not reach the server. Check that the backend is running, then retry.", [], requestId);
  }
  let data: unknown = null;
  try {
    data = await resp.json();
  } catch {
    throw new ApiError(resp.status, "bad_response", `Server returned a non-JSON response (HTTP ${resp.status}).`, [], requestId);
  }
  if (!resp.ok) {
    const e = (data as { error?: { code: string; message: string; fields?: FieldError[] }; request_id?: string }) ?? {};
    throw new ApiError(
      resp.status,
      e.error?.code ?? "http_error",
      e.error?.message ?? `HTTP ${resp.status}`,
      e.error?.fields ?? [],
      e.request_id ?? requestId,
    );
  }
  return data as T & Envelope;
}
