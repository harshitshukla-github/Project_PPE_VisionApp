import {
  isComplianceCheck,
  isConsent,
  isHealth,
  isJobs,
  isWorkerLogin,
  isWorkerMe,
} from "../shapes";
import { METRO_MANIFEST } from "../../testing/fixtures";

const WORKER = { worker_id: "W-0042", display_name: "Asha Verma" };
const NOTICE = { version: 2, text: "Photos are kept…", training_question: "Can we also keep them?" };

/** Real answers from the PPB server (docs/auth-api.md, docs/checks-api.md), one per check. */
const SERVER = {
  health: { status: "ok", model_loaded: true, model_name: "yolo11l", device: "cpu" },
  jobs: {
    general_labor: { required: ["hardhat", "safety_vest", "boots"], pending: [] },
    welder: { required: ["hardhat", "goggles"], pending: ["face_shield"] },
  },
  login: {
    token: "tok-123",
    token_type: "bearer",
    expires_at: "2026-10-16T03:12:00Z",
    must_change_pin: false,
    worker: WORKER,
  },
  me: { worker: WORKER, must_change_pin: true, expires_at: "2026-10-16T03:12:00Z" },
  consent: { notice: NOTICE, seen_version: null, training: false, updated_at: null },
  check: {
    worker_id: "W-0042",
    job_category: "general_labor",
    verdict: "NEEDS_REVIEW",
    detections: [{ class: "hardhat", confidence: 0.8, bbox: [1, 2, 3, 4] }],
    missing_equipment: ["boots"],
    violations_detected: [],
    unverifiable_equipment: [],
    explanation: null,
  },
};

/** The same answer with a field a newer server might add. In the job list, that's inside a job. */
const added = (answer: object) => ({ ...answer, added_later: 1 });

const CHECKS: [string, (body: unknown) => boolean, unknown, unknown][] = [
  ["health", isHealth, SERVER.health, added(SERVER.health)],
  ["jobs", isJobs, SERVER.jobs, { ...SERVER.jobs, welder: added(SERVER.jobs.welder) }],
  ["login", isWorkerLogin, SERVER.login, added(SERVER.login)],
  ["me", isWorkerMe, SERVER.me, added(SERVER.me)],
  ["consent", isConsent, SERVER.consent, added(SERVER.consent)],
  ["check", isComplianceCheck, SERVER.check, added(SERVER.check)],
];

describe.each(CHECKS)("the %s check", (_name, isExpected, real, newer) => {
  it("accepts the PPB server's answer", () => {
    expect(isExpected(real)).toBe(true);
  });

  it("accepts it with fields a newer server might add", () => {
    expect(isExpected(newer)).toBe(true);
  });

  it("refuses Metro's manifest, which Metro sends on every path", () => {
    expect(isExpected(METRO_MANIFEST)).toBe(false);
  });

  it("refuses anything that isn't a JSON object", () => {
    for (const other of [null, "ok", 200, [], [real]]) expect(isExpected(other)).toBe(false);
  });
});

it("accepts an empty job list (a server with no jobs set up yet)", () => {
  expect(isJobs({})).toBe(true);
});

it("refuses a worker answer without the worker, the crash of 2026-12-13", () => {
  expect(isWorkerMe({ must_change_pin: false })).toBe(false);
  expect(isWorkerMe({ must_change_pin: false, worker: { display_name: "Asha Verma" } })).toBe(false);
  expect(isWorkerLogin({ ...SERVER.login, worker: undefined })).toBe(false);
});

it("refuses a check answer with a verdict the app doesn't know", () => {
  expect(isComplianceCheck({ ...SERVER.check, verdict: "MAYBE" })).toBe(false);
});

it("accepts consent that has been answered (seen_version a number)", () => {
  expect(isConsent({ ...SERVER.consent, seen_version: 2, training: true })).toBe(true);
});
