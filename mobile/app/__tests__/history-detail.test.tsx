import AsyncStorage from "@react-native-async-storage/async-storage";
import { render, screen } from "@testing-library/react-native";

import HistoryDetailScreen from "../history-detail";
import { SessionProvider } from "../../src/context/SessionContext";
import { SIGNED_IN } from "../../src/testing/fixtures";
import { addHistoryEntry } from "../../src/storage/history";
import type { ComplianceCheckResponse } from "../../src/api/types";

jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

let mockParams: { id?: string } = {};
jest.mock("expo-router", () => ({
  useLocalSearchParams: () => mockParams,
}));

const mockFetch = jest.fn();
// @ts-expect-error - test-only global fetch stub
global.fetch = mockFetch;

const FAIL_RESULT: ComplianceCheckResponse = {
  worker_id: "W-0042",
  job_category: "welder",
  timestamp: "2026-07-29T13:08:34.000Z",
  verdict: "FAIL",
  confidence_avg: 0.4,
  detections: [],
  missing_equipment: ["goggles"],
  violations_detected: ["no_hardhat"],
  unverifiable_equipment: ["boots"],
  explanation: "You're missing your goggles and hardhat.",
  model_used: "yolo26n",
  inference_time_ms: 30.1,
  gemini_invoked: true,
};

async function renderDetail() {
  return render(
    <SessionProvider initialAuth={SIGNED_IN}>
      <HistoryDetailScreen />
    </SessionProvider>,
  );
}

beforeEach(async () => {
  await AsyncStorage.clear();
  mockFetch.mockReset();
  mockFetch.mockImplementation(() => new Promise(() => {}));
  mockParams = {};
});

describe("HistoryDetailScreen", () => {
  it("shows a not-found state for an unknown id", async () => {
    mockParams = { id: "does-not-exist" };

    await renderDetail();

    expect(await screen.findByText("Not found")).toBeTruthy();
  });

  it("renders a stored NEEDS_REVIEW entry with Gemini's findings", async () => {
    const [entry] = await addHistoryEntry({
      ...FAIL_RESULT,
      verdict: "NEEDS_REVIEW",
      missing_equipment: ["goggles"],
      violations_detected: [],
      unverifiable_equipment: [],
      explanation: null,
      verdict_source: "detector+gemini",
      verification: {
        model: "gemini-2.5-flash",
        elapsed_ms: 3100,
        items: [
          { item: "goggles", status: "uncertain", confidence: 0.4, reason: "eyes are out of frame" },
        ],
      },
    });
    mockParams = { id: entry.id };

    await renderDetail();

    expect(await screen.findByText("Needs review")).toBeTruthy();
    expect(
      screen.getByText("Couldn't verify: Goggles — ask your supervisor to confirm."),
    ).toBeTruthy();
    expect(screen.getByText("eyes are out of frame")).toBeTruthy();
    expect(screen.queryByText("FAIL")).toBeNull();
  });

  it("still renders an entry saved before verdict_source/verification existed", async () => {
    // FAIL_RESULT carries neither field — exactly what pre-upgrade history looks like.
    const [entry] = await addHistoryEntry(FAIL_RESULT);
    mockParams = { id: entry.id };

    await renderDetail();

    expect(await screen.findByText("FAIL")).toBeTruthy();
    expect(screen.queryByText("What we checked")).toBeNull();
  });

  it("shows a result without a photo, even for an entry an older build saved with one", async () => {
    // eslint-disable-next-line @typescript-eslint/no-require-imports
    const { __files, __CACHE_URI } = require("expo-file-system") as { __files: Set<string>; __CACHE_URI: string };
    const oldPhoto = `${__CACHE_URI}Camera/old.jpg`;
    await AsyncStorage.setItem(
      "@ppb/history",
      JSON.stringify([{ id: "old-1", result: FAIL_RESULT, imageUri: oldPhoto }]),
    );
    mockParams = { id: "old-1" };

    await renderDetail();
    __files.add(oldPhoto); // even if the file were still there, it isn't shown

    expect(await screen.findByText("FAIL")).toBeTruthy();
    expect(screen.getByText("You're missing your goggles and hardhat.")).toBeTruthy();
    expect(screen.queryByTestId("check-result-photo")).toBeNull();
    expect(screen.queryByTestId("check-result-photo-container")).toBeNull();
  });

  it("renders the matching entry's full check result", async () => {
    const [entry] = await addHistoryEntry(FAIL_RESULT);
    mockParams = { id: entry.id };

    await renderDetail();

    expect(await screen.findByText("FAIL")).toBeTruthy();
    expect(screen.getByText("You're missing your goggles and hardhat.")).toBeTruthy();
    expect(screen.getByText("Goggles")).toBeTruthy();
    expect(screen.getByText("No Hardhat")).toBeTruthy();
    expect(screen.getByText("Boots")).toBeTruthy();
  });
});
