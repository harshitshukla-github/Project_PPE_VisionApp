/**
 * Single API client module — per INSTRUCTIONS.md §7, screens never call
 * fetch directly; every backend call goes through here.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";
import { File } from "expo-file-system";
import * as SecureStore from "expo-secure-store";

import {
  isComplianceCheck,
  isConsent,
  isHealth,
  isJobs,
  isWorkerLogin,
  isWorkerMe,
} from "./shapes";
import type {
  ComplianceCheckResponse,
  ConsentState,
  HealthResponse,
  JobsResponse,
  WorkerLoginResponse,
  WorkerMeResponse,
} from "./types";

const SERVER_URL_KEY = "@ppb/server_url";

function cleanUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

/**
 * The server address this build came with, so a worker doesn't have to type
 * one: EXPO_PUBLIC_SERVER_URL when the app was built (docs/deployment.md).
 * Null when it wasn't set, as in development, where every network is different
 * (INSTRUCTIONS.md §5: localhost on the phone is the phone itself).
 */
export function builtInServerUrl(): string | null {
  // Expo puts the value into the bundle only where it is written out exactly like this.
  return cleanUrl(process.env.EXPO_PUBLIC_SERVER_URL ?? "") || null;
}

/** The address saved in Settings, or else the built-in one. Null when there is neither. */
export async function getServerUrl(): Promise<string | null> {
  return (await AsyncStorage.getItem(SERVER_URL_KEY)) || builtInServerUrl();
}

/**
 * Saves the server base URL (e.g. "http://192.168.1.5:8000"), trimmed and
 * without a trailing slash. The built-in address, or an empty one, isn't saved
 * but clears what was: the app then follows the built-in address, including
 * when an update of the app changes it.
 */
export async function setServerUrl(url: string): Promise<void> {
  const cleaned = cleanUrl(url);
  if (!cleaned || cleaned === builtInServerUrl()) {
    await AsyncStorage.removeItem(SERVER_URL_KEY);
  } else {
    await AsyncStorage.setItem(SERVER_URL_KEY, cleaned);
  }
}

const WORKER_ID_KEY = "@ppb/worker_id";

/** The last worker ID that signed in on this phone — only pre-fills the login form. */
export async function getWorkerId(): Promise<string | null> {
  return AsyncStorage.getItem(WORKER_ID_KEY);
}

/** Remembers the worker ID, trimmed, so the login form can pre-fill it. */
export async function setWorkerId(id: string): Promise<void> {
  await AsyncStorage.setItem(WORKER_ID_KEY, id.trim());
}

// docs/auth-api.md §8: the session token lives in expo-secure-store, never AsyncStorage.
const TOKEN_KEY = "ppb_worker_token";

/** undefined = not read from secure storage yet; null = known to be absent. */
let cachedToken: string | null | undefined;

/** The worker's session token, or null when signed out. */
export async function getToken(): Promise<string | null> {
  if (cachedToken !== undefined) return cachedToken;
  try {
    cachedToken = await SecureStore.getItemAsync(TOKEN_KEY);
  } catch {
    cachedToken = null;
  }
  return cachedToken;
}

/**
 * Keeps the token in secure storage. If storage fails the token still lives
 * in memory, so this session works but won't survive an app restart.
 */
export async function setToken(token: string): Promise<void> {
  cachedToken = token;
  try {
    await SecureStore.setItemAsync(TOKEN_KEY, token);
  } catch {
    // Memory copy above is enough for this session.
  }
}

/** Forgets the token. Always clears the in-memory copy, whatever storage does. */
export async function clearToken(): Promise<void> {
  cachedToken = null;
  try {
    await SecureStore.deleteItemAsync(TOKEN_KEY);
  } catch {
    // Nothing more to do — the in-memory copy is already gone.
  }
}

/**
 * Thrown by every client function on a failed request. `status` is 0 for
 * client-side/network failures. `code` and `retryAfterS` come from the
 * backend's error body (docs/auth-api.md §3) when it sent them. `body` is that
 * whole JSON body, for an error that carries more: `409 notice_changed` has
 * the current notice in `body.notice` (docs/checks-api.md §5).
 */
export class ApiError extends Error {
  status: number;
  code?: string;
  retryAfterS?: number;
  body?: Record<string, unknown>;

  constructor(
    status: number,
    message: string,
    code?: string,
    retryAfterS?: number,
    body?: Record<string, unknown>,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.retryAfterS = retryAfterS;
    this.body = body;
  }
}

async function apiUrl(path: string): Promise<string> {
  const base = await getServerUrl();
  if (!base) {
    throw new ApiError(0, "No server URL configured. Set it in Settings.");
  }
  return `${base}/api/v1${path}`;
}

/** An answer that isn't the PPB server's: most likely the URL in Settings is wrong. */
export const NOT_PPB_SERVER =
  "That address doesn't answer like the PPB server — check the URL in Settings.";

/**
 * Words for a failed answer that carries none of the PPB server's own. It comes
 * from the HTTPS proxy in front of it (deploy/Caddyfile: 413 for a photo over
 * 25 MB, 502 while the server restarts), from the server crashing on the
 * request (500, plain text), or from something that isn't the PPB server at all.
 */
function wordsForStatus(status: number): string {
  if (status === 413) return "The photo is too large. Take a new one and try again.";
  if (status === 502 || status === 503 || status === 504) {
    return "The server is busy. Try again in a minute.";
  }
  if (status >= 500) {
    return "Something went wrong on the server. Try again in a minute. If it keeps happening, tell your supervisor.";
  }
  // The PPB server explains every other refusal itself, even for an unknown path.
  return NOT_PPB_SERVER;
}

/** The server's own sentence from an error body (docs/auth-api.md §3), if it has one. */
function detailOf(body: unknown): string | undefined {
  const detail = (body as { detail?: unknown } | null | undefined)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d: { msg?: string } | null) => d?.msg ?? JSON.stringify(d)).join(", ");
  }
  return undefined;
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    body = undefined;
  }
  const message = detailOf(body) || wordsForStatus(response.status);
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return new ApiError(response.status, message);
  }
  const whole = body as Record<string, unknown>;
  return new ApiError(
    response.status,
    message,
    typeof whole.code === "string" ? whole.code : undefined,
    typeof whole.retry_after_s === "number" ? whole.retry_after_s : undefined,
    whole,
  );
}

/**
 * @param isExpected Checks a successful JSON answer has what the caller relies on
 *   (src/api/shapes.ts). One that doesn't, or isn't JSON at all, is refused with
 *   NOT_PPB_SERVER rather than passed on to a screen.
 */
async function requestJson<T>(
  path: string,
  init?: RequestInit,
  isExpected?: (body: unknown) => boolean,
): Promise<T> {
  // Let a missing-server-URL ApiError propagate as-is (distinct message).
  const url = await apiUrl(path);

  // Send the session token on every call once signed in. Endpoints that don't
  // need it ignore it, and the server never falls back to a form field when a
  // token was sent (docs/auth-api.md §5).
  const token = await getToken();
  const finalInit: RequestInit | undefined = token
    ? { ...init, headers: { ...(init?.headers as Record<string, string>), Authorization: `Bearer ${token}` } }
    : init;

  let response: Response;
  try {
    response = await fetch(url, finalInit);
  } catch (error) {
    // The worker only needs "Can't reach server". In development, also log what
    // fetch really threw: a request fetch can't send (SDK 58's "Unsupported
    // FormDataPart implementation", #60) looks just like a network problem otherwise.
    // Only the method, the path and the error: never the token or the body.
    if (__DEV__) console.warn(`[api] ${init?.method ?? "GET"} ${path} failed:`, error);
    throw new ApiError(0, "Can't reach server — check the URL in Settings.");
  }

  if (!response.ok) {
    throw await toApiError(response);
  }
  if (response.status === 204) {
    return undefined as T;
  }
  let body: unknown;
  try {
    body = await response.json();
  } catch {
    body = undefined;
  }
  if (body === undefined || (isExpected && !isExpected(body))) {
    if (__DEV__) console.warn(`[api] ${init?.method ?? "GET"} ${path}: the answer isn't the PPB server's`);
    throw new ApiError(0, NOT_PPB_SERVER);
  }
  return body as T;
}

function postJson<T>(path: string, body: unknown, isExpected?: (body: unknown) => boolean): Promise<T> {
  return requestJson<T>(
    path,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    isExpected,
  );
}

/** GET /api/v1/health — used for the Settings screen connection indicator. */
export function getHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health", undefined, isHealth);
}

/** GET /api/v1/jobs — populates the job dropdown. Never hardcode job categories. */
export function getJobs(): Promise<JobsResponse> {
  return requestJson<JobsResponse>("/jobs", undefined, isJobs);
}

/** POST /api/v1/auth/worker/login. The caller stores the returned token with setToken(). */
export function workerLogin(workerId: string, pin: string): Promise<WorkerLoginResponse> {
  return postJson<WorkerLoginResponse>(
    "/auth/worker/login",
    { worker_id: workerId.trim(), pin },
    isWorkerLogin,
  );
}

/** GET /api/v1/auth/worker/me — is the stored token still good, and does the PIN need changing? */
export function getWorkerMe(): Promise<WorkerMeResponse> {
  return requestJson<WorkerMeResponse>("/auth/worker/me", undefined, isWorkerMe);
}

/** POST /api/v1/auth/worker/pin — swaps the issued PIN for one the worker chose. */
export function changeWorkerPin(currentPin: string, newPin: string): Promise<void> {
  return postJson<void>("/auth/worker/pin", {
    current_pin: currentPin,
    new_pin: newPin,
  });
}

/**
 * GET /api/v1/auth/worker/consent — the photo notice in the server's words,
 * and what this worker last answered (docs/checks-api.md §5). Needs a worker
 * who has chosen their own PIN (403 pin_change_required otherwise).
 */
export function getConsent(): Promise<ConsentState> {
  return requestJson<ConsentState>("/auth/worker/consent", undefined, isConsent);
}

/**
 * PUT /api/v1/auth/worker/consent — the worker's answer to the notice they
 * were shown. `version` is that notice's; if the notice has changed since, the
 * server answers 409 notice_changed with the current one in `body.notice`.
 */
export function answerConsent(version: number, training: boolean): Promise<ConsentState> {
  return requestJson<ConsentState>(
    "/auth/worker/consent",
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ version, training }),
    },
    isConsent,
  );
}

/**
 * POST /api/v1/auth/worker/logout, then forget the token — whatever the
 * server said, so a failed request can never leave the worker signed in.
 */
export async function workerLogout(): Promise<void> {
  try {
    await requestJson<void>("/auth/worker/logout", { method: "POST" });
  } catch {
    // Offline or already expired: the local sign-out below still happens.
  } finally {
    await clearToken();
  }
}

/** The photo as a form part, read by whichever `fetch` sends it. */
export interface PhotoPart {
  uri: string;
  name: string;
  type: string;
  bytes: () => Promise<Uint8Array>;
}

/**
 * The photo as a form part that both of SDK 58's `fetch` implementations can
 * send, so a check's upload doesn't depend on any setting
 * (docs/release-checklist.md §1, "A check's upload works without mobile/.env"):
 *
 * - Expo's `fetch`, the default, reads the photo through `bytes()`. It refuses
 *   React Native's `{ uri, name, type }` shape on its own ("Unsupported
 *   FormDataPart implementation").
 * - React Native's `fetch`, still used where `EXPO_PUBLIC_USE_RN_FETCH` is set
 *   (an old local `mobile/.env`), sends the file at `uri` and ignores `bytes()`.
 *
 * Either way the server gets the same JPEG, named photo.jpg.
 */
export function photoPart(uri: string): PhotoPart {
  return {
    uri,
    name: "photo.jpg",
    type: "image/jpeg",
    bytes: () => new File(uri).bytes(),
  };
}

export interface ComplianceCheckParams {
  /** Local file URI from expo-camera / expo-image-picker. */
  imageUri: string;
  /** Must be a key from getJobs(). */
  jobCategory: string;
}

/**
 * POST /api/v1/compliance/check — the core request. Resolves to PASS, FAIL,
 * or NEEDS_REVIEW; the backend may spend several seconds on a Gemini second
 * opinion before answering, and there is deliberately no client-side timeout.
 *
 * The worker is identified by the session token, not a form field.
 */
export async function postComplianceCheck(
  params: ComplianceCheckParams,
): Promise<ComplianceCheckResponse> {
  const formData = new FormData();
  // Not a real Blob (see photoPart), hence the cast.
  formData.append("image", photoPart(params.imageUri) as unknown as Blob);
  formData.append("job_category", params.jobCategory);

  return requestJson<ComplianceCheckResponse>(
    "/compliance/check",
    { method: "POST", body: formData },
    isComplianceCheck,
  );
}
