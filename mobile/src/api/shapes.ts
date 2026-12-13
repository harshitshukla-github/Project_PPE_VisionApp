/**
 * Is a successful answer really the PPB server's? Each check looks only at the fields the
 * app relies on, so a newer server that adds fields still passes.
 *
 * Without them, any address that answers "200" with some JSON passes for the server. Metro,
 * for example, answers every path with the app's manifest: with the server URL set to Metro's
 * port, the app took the manifest as "who is signed in" and crashed on the missing worker,
 * before Settings could be opened to fix the URL.
 */
import type { Verdict } from "./types";

type Fields = Record<string, unknown>;

function isObject(value: unknown): value is Fields {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isString(value: unknown): value is string {
  return typeof value === "string";
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every(isString);
}

const VERDICTS: readonly Verdict[] = ["PASS", "FAIL", "NEEDS_REVIEW"];

/** GET /health: Settings shows the model and the device. */
export function isHealth(body: unknown): boolean {
  return isObject(body) && isString(body.status) && isString(body.model_name) && isString(body.device);
}

/** GET /jobs: a map of job → its required and pending items (it may be empty). */
export function isJobs(body: unknown): boolean {
  return (
    isObject(body) &&
    Object.values(body).every(
      (job) => isObject(job) && isStringArray(job.required) && isStringArray(job.pending),
    )
  );
}

function isWorker(value: unknown): boolean {
  return isObject(value) && isString(value.worker_id) && isString(value.display_name);
}

/** POST /auth/worker/login. */
export function isWorkerLogin(body: unknown): boolean {
  return (
    isObject(body) &&
    isString(body.token) &&
    typeof body.must_change_pin === "boolean" &&
    isWorker(body.worker)
  );
}

/** GET /auth/worker/me. */
export function isWorkerMe(body: unknown): boolean {
  return isObject(body) && typeof body.must_change_pin === "boolean" && isWorker(body.worker);
}

/** GET and PUT /auth/worker/consent. */
export function isConsent(body: unknown): boolean {
  if (!isObject(body) || !isObject(body.notice)) return false;
  const { notice } = body;
  return (
    typeof notice.version === "number" &&
    isString(notice.text) &&
    isString(notice.training_question) &&
    typeof body.training === "boolean" &&
    (body.seen_version === null || typeof body.seen_version === "number")
  );
}

/** POST /compliance/check: what the Result screen and History show. */
export function isComplianceCheck(body: unknown): boolean {
  return (
    isObject(body) &&
    VERDICTS.includes(body.verdict as Verdict) &&
    Array.isArray(body.detections) &&
    isStringArray(body.missing_equipment) &&
    isStringArray(body.unverifiable_equipment)
  );
}
