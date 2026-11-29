import AsyncStorage from "@react-native-async-storage/async-storage";

import { addHistoryEntry, getHistory } from "../history";
import type { ComplianceCheckResponse } from "../../api/types";

jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

// The in-memory stand-in in mobile/__mocks__/expo-file-system.js.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const { __files, __CACHE_URI } = require("expo-file-system") as { __files: Set<string>; __CACHE_URI: string };

const HISTORY_KEY = "@ppb/history";

beforeEach(async () => {
  await AsyncStorage.clear();
});

function makeResult(overrides: Partial<ComplianceCheckResponse> = {}): ComplianceCheckResponse {
  return {
    worker_id: "W-0042",
    job_category: "welder",
    timestamp: "2026-07-29T13:08:34Z",
    verdict: "PASS",
    confidence_avg: 0.85,
    detections: [],
    missing_equipment: [],
    violations_detected: [],
    unverifiable_equipment: [],
    explanation: null,
    model_used: "yolo26n",
    inference_time_ms: 30.1,
    gemini_invoked: false,
    ...overrides,
  };
}

describe("history storage", () => {
  it("returns an empty list when nothing has been recorded yet", async () => {
    await expect(getHistory()).resolves.toEqual([]);
  });

  it("round-trips a recorded entry: the result, and no photo", async () => {
    const result = makeResult();
    await addHistoryEntry(result);

    const history = await getHistory();
    expect(history).toHaveLength(1);
    expect(history[0]).toEqual({ id: expect.any(String), result });
    expect(await AsyncStorage.getItem(HISTORY_KEY)).not.toContain("imageUri");
  });

  describe("entries saved by an older build, with a photo (docs/release-checklist.md §1)", () => {
    const camera = `${__CACHE_URI}Camera/old.jpg`;
    const elsewhere = "file:///storage/emulated/0/DCIM/Camera/original.jpg";

    beforeEach(() => {
      __files.clear();
      __files.add(camera);
      __files.add(elsewhere);
    });

    it("deletes the app's copies once, drops the field, and keeps the results", async () => {
      await AsyncStorage.setItem(
        HISTORY_KEY,
        JSON.stringify([
          { id: "a", result: makeResult({ worker_id: "W-0001" }), imageUri: camera },
          { id: "b", result: makeResult({ worker_id: "W-0002" }), imageUri: elsewhere },
        ]),
      );

      const history = await getHistory();

      expect(history).toEqual([
        { id: "a", result: makeResult({ worker_id: "W-0001" }) },
        { id: "b", result: makeResult({ worker_id: "W-0002" }) },
      ]);
      expect(__files.has(camera)).toBe(false);
      expect(__files.has(elsewhere)).toBe(true); // not the app's copy: never touched
      expect(await AsyncStorage.getItem(HISTORY_KEY)).not.toContain("imageUri");
    });

    it("writes the cleaned list once; later reads leave storage alone", async () => {
      await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify([{ id: "a", result: makeResult(), imageUri: camera }]));
      await getHistory();
      // The storage mock's setItem is itself a jest.fn: count its calls (no spy to restore).
      const writes = () => (AsyncStorage.setItem as jest.Mock).mock.calls.length;
      const before = writes();
      await getHistory();
      await getHistory();
      expect(writes()).toBe(before);
    });
  });

  it("round-trips the Gemini second-opinion fields", async () => {
    const result = makeResult({
      verdict: "NEEDS_REVIEW",
      verdict_source: "detector+gemini",
      verification: {
        model: "gemini-2.5-flash",
        elapsed_ms: 3100,
        items: [{ item: "safety_vest", status: "uncertain", confidence: 0.5, reason: "torso out of frame" }],
      },
    });
    await addHistoryEntry(result);

    const [entry] = await getHistory();
    expect(entry.result.verdict).toBe("NEEDS_REVIEW");
    expect(entry.result.verification?.items[0].reason).toBe("torso out of frame");
  });

  it("orders entries most-recent-first", async () => {
    await addHistoryEntry(makeResult({ worker_id: "W-0001" }));
    await addHistoryEntry(makeResult({ worker_id: "W-0002" }));

    const history = await getHistory();
    expect(history.map((e) => e.result.worker_id)).toEqual(["W-0002", "W-0001"]);
  });

  it("gives each entry a unique id even for the same timestamp", async () => {
    const result = makeResult();
    await addHistoryEntry(result);
    await addHistoryEntry(result);

    const [first, second] = await getHistory();
    expect(first.id).not.toBe(second.id);
  });

  it("caps the list at 100 entries, dropping the oldest", async () => {
    for (let i = 0; i < 101; i++) {
      await addHistoryEntry(makeResult({ worker_id: `W-${i}` }));
    }

    const history = await getHistory();
    expect(history).toHaveLength(100);
    expect(history[0].result.worker_id).toBe("W-100");
    expect(history[history.length - 1].result.worker_id).toBe("W-1");
  });
});
