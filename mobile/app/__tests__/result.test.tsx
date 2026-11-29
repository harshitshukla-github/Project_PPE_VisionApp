import { fireEvent, render, screen } from "@testing-library/react-native";

import ResultScreen from "../result";
import { SessionProvider, useSession } from "../../src/context/SessionContext";
import type { ComplianceCheckResponse } from "../../src/api/types";
import { useEffect } from "react";
import { Text } from "react-native";

jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

const mockReplace = jest.fn();
jest.mock("expo-router", () => ({
  useRouter: () => ({ replace: mockReplace, push: jest.fn() }),
}));

const mockFetch = jest.fn();
// @ts-expect-error - test-only global fetch stub
global.fetch = mockFetch;

const PASS_RESULT: ComplianceCheckResponse = {
  worker_id: "W-0042",
  job_category: "welder",
  timestamp: "2026-07-29T13:08:34Z",
  verdict: "PASS",
  confidence_avg: 0.85,
  detections: [{ class: "hardhat", confidence: 0.85, bbox: [1, 2, 3, 4] }],
  missing_equipment: [],
  violations_detected: [],
  unverifiable_equipment: ["boots"],
  explanation: null,
  model_used: "yolo26n",
  inference_time_ms: 30.1,
  gemini_invoked: false,
};

const FAIL_RESULT: ComplianceCheckResponse = {
  ...PASS_RESULT,
  verdict: "FAIL",
  missing_equipment: ["goggles"],
  violations_detected: ["no_hardhat"],
  explanation: "You're missing your goggles and hardhat.",
  gemini_invoked: true,
};

/** Seeds SessionContext.lastCheck before ResultScreen renders. */
function Seed({ result }: { result: ComplianceCheckResponse }) {
  const { recordCheck } = useSession();
  useEffect(() => {
    recordCheck(result, "file:///photo.jpg");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  return null;
}

async function renderResult(result?: ComplianceCheckResponse) {
  return render(
    <SessionProvider>
      {result && <Seed result={result} />}
      <ResultScreen />
    </SessionProvider>,
  );
}

beforeEach(() => {
  mockFetch.mockReset();
  mockReplace.mockReset();
  // SessionProvider fetches jobs on mount; keep it quiet/pending for these tests.
  mockFetch.mockImplementation(() => new Promise(() => {}));
});

describe("ResultScreen", () => {
  it("shows an empty state when there's no check yet", async () => {
    await renderResult();

    expect(await screen.findByText("No check yet")).toBeTruthy();
  });

  it("renders a PASS result with detections and unverifiable equipment in amber", async () => {
    await renderResult(PASS_RESULT);

    expect(await screen.findByText("PASS")).toBeTruthy();
    expect(screen.getByText("Hardhat — 85%")).toBeTruthy();
    expect(screen.getByText("Verify manually")).toBeTruthy();
    expect(screen.getByText("Boots")).toBeTruthy();
    expect(screen.queryByText(/missing/i)).toBeNull();
  });

  it("renders a FAIL result with explanation, missing equipment, and violations", async () => {
    await renderResult(FAIL_RESULT);

    expect(await screen.findByText("FAIL")).toBeTruthy();
    expect(
      screen.getByText("You're missing your goggles and hardhat."),
    ).toBeTruthy();
    expect(screen.getByText("Missing equipment")).toBeTruthy();
    expect(screen.getByText("Goggles")).toBeTruthy();
    expect(screen.getByText("Violations detected")).toBeTruthy();
    expect(screen.getByText("No Hardhat")).toBeTruthy();
  });

  it("renders NEEDS_REVIEW as a non-accusing amber state with 'Retake photo' as the action", async () => {
    await renderResult({
      ...PASS_RESULT,
      verdict: "NEEDS_REVIEW",
      detections: [],
      missing_equipment: ["safety_vest"],
      unverifiable_equipment: [],
      explanation: null,
    });

    expect(await screen.findByText("Needs review")).toBeTruthy();
    expect(
      screen.getByText("Couldn't verify: Safety Vest — ask your supervisor to confirm."),
    ).toBeTruthy();
    expect(screen.getByText("Retake photo")).toBeTruthy();
    expect(screen.queryByText("Check again")).toBeNull();
    expect(screen.queryByText("FAIL")).toBeNull();
  });

  it("keeps 'Check again' as the action for PASS and FAIL", async () => {
    await renderResult(PASS_RESULT);
    expect(await screen.findByText("Check again")).toBeTruthy();
    expect(screen.queryByText("Retake photo")).toBeNull();
  });

  it("loops back to Capture from 'Retake photo'", async () => {
    await renderResult({ ...PASS_RESULT, verdict: "NEEDS_REVIEW", missing_equipment: ["gloves"] });

    await fireEvent.press(await screen.findByText("Retake photo"));

    expect(mockReplace).toHaveBeenCalledWith("/capture");
  });
});

describe("the photo on Result (docs/release-checklist.md §1)", () => {
  // The in-memory stand-in in mobile/__mocks__/expo-file-system.js.
  // eslint-disable-next-line @typescript-eslint/no-require-imports
  const { __files, __CACHE_URI } = require("expo-file-system") as { __files: Set<string>; __CACHE_URI: string };
  const PHOTO = `${__CACHE_URI}Camera/shot.jpg`;

  function SeedPhoto() {
    const { recordCheck } = useSession();
    useEffect(() => {
      recordCheck(FAIL_RESULT, PHOTO);
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);
    return null;
  }

  /** Result inside the app, or the app after the worker has left Result. */
  const app = (onResult: boolean) => (
    <SessionProvider>
      <SeedPhoto />
      {onResult ? <ResultScreen /> : <Text>CAPTURE-STUB</Text>}
    </SessionProvider>
  );

  beforeEach(() => __files.clear());

  it("is shown while the worker reads the result, and deleted once they leave", async () => {
    await render(app(true));
    // Taken after start-up, as on a phone: the start-up sweep has already run by now.
    __files.add(PHOTO);
    expect(await screen.findByTestId("check-result-photo")).toBeTruthy();

    await screen.rerender(app(true)); // the app re-rendering isn't leaving
    expect(__files.has(PHOTO)).toBe(true);

    await screen.rerender(app(false));
    expect(screen.getByText("CAPTURE-STUB")).toBeTruthy();
    expect(__files.has(PHOTO)).toBe(false);
  });
});
