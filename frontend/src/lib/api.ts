import type { ApiError } from "@/types/api";

const PREFIX = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");
export class ApiRequestError extends Error {
  status: number; code?: string; step?: unknown;
  constructor(message: string, status: number, body?: ApiError) { super(message); this.name = "ApiRequestError"; this.status = status; this.code = body?.code; this.step = body?.step; }
}
function errorMessage(payload: unknown, status: number) {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as ApiError).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) return detail.map(item => `${(item.loc || []).filter(x => x !== "body").join(" → ")}: ${item.msg || "Invalid value"}`).join(". ") || "Please check the information you entered.";
  }
  return typeof payload === "string" && payload ? payload : `Request failed (${status})`;
}
export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type") && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const response = await fetch(`${PREFIX}${path.startsWith("/") ? path : `/${path}`}`, { ...init, headers, credentials: "include", cache: "no-store" });
  if (response.status === 204) return undefined as T;
  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    if (response.status === 401 && path !== "/auth/signin" && typeof window !== "undefined") window.location.assign("/login");
    const body = typeof payload === "object" && payload ? payload as ApiError : undefined;
    throw new ApiRequestError(errorMessage(payload, response.status), response.status, body);
  }
  return payload as T;
}
export async function apiBlob(path: string): Promise<Blob> {
  const response = await fetch(`${PREFIX}${path}`, { credentials: "same-origin", cache: "no-store" });
  if (!response.ok) {
    if (response.status === 401 && typeof window !== "undefined") window.location.assign("/login");
    throw new ApiRequestError("Voice playback is unavailable right now.", response.status);
  }
  return response.blob();
}
