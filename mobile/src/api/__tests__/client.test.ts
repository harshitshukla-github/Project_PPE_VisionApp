import AsyncStorage from "@react-native-async-storage/async-storage";

import * as SecureStore from "expo-secure-store";

import { METRO_MANIFEST, fail, failWithoutJson } from "../../testing/fixtures";
import {
  ApiError,
  NOT_PPB_SERVER,
  answerConsent,
  changeWorkerPin,
  clearToken,
  getConsent,
  getHealth,
  getJobs,
  getServerUrl,
  getToken,
  getWorkerMe,
  postComplianceCheck,
  setServerUrl,
  setToken,
  workerLogin,
  workerLogout,
} from "../client";

// The community AsyncStorage package ships an official in-memory jest mock —
// use it instead of hand-rolling one, so persistence semantics match reality.
jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

const mockFetch = jest.fn();
// @ts-expect-error - test-only global fetch stub
global.fetch = mockFetch;

beforeEach(async () => {
  await AsyncStorage.clear();
  await clearToken();
  mockFetch.mockReset();
});

describe("server URL persistence (Settings screen depends on this)", () => {
  it("returns null when nothing has been configured yet", async () => {
    await expect(getServerUrl()).resolves.toBeNull();
  });

  it("round-trips a URL, trimmed and without a trailing slash", async () => {
    await setServerUrl("  http://192.168.1.5:8000/  ");
    await expect(getServerUrl()).resolves.toBe("http://192.168.1.5:8000");
  });

  describe("in a build with EXPO_PUBLIC_SERVER_URL set", () => {
    beforeEach(() => {
      process.env.EXPO_PUBLIC_SERVER_URL = " https://ppb.example.com/ ";
    });
    afterEach(() => {
      delete process.env.EXPO_PUBLIC_SERVER_URL;
    });

    it("uses the built-in address, tidied, when none has been saved", async () => {
      await expect(getServerUrl()).resolves.toBe("https://ppb.example.com");

      mockFetch.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({}) });
      await getJobs();
      expect(mockFetch.mock.calls[0][0]).toBe("https://ppb.example.com/api/v1/jobs");
    });

    it("lets an address saved in Settings win over it", async () => {
      await setServerUrl("http://192.168.1.5:8000");
      await expect(getServerUrl()).resolves.toBe("http://192.168.1.5:8000");
    });

    it("goes back to it when an empty address is saved", async () => {
      await setServerUrl("http://192.168.1.5:8000");
      await setServerUrl("  ");
      await expect(getServerUrl()).resolves.toBe("https://ppb.example.com");
    });

    it("doesn't save the built-in address itself, so an update that changes it reaches the phone", async () => {
      await setServerUrl("https://ppb.example.com/");
      process.env.EXPO_PUBLIC_SERVER_URL = "https://new.example.com";
      await expect(getServerUrl()).resolves.toBe("https://new.example.com");
    });
  });

  it("treats an empty EXPO_PUBLIC_SERVER_URL as none", async () => {
    process.env.EXPO_PUBLIC_SERVER_URL = "";
    await expect(getServerUrl()).resolves.toBeNull();
    delete process.env.EXPO_PUBLIC_SERVER_URL;
  });
});

describe("requestJson error handling (exercised via getHealth/getJobs)", () => {
  it("throws ApiError(0) with a clear message when no server URL is set", async () => {
    await expect(getHealth()).rejects.toMatchObject({
      name: "ApiError",
      status: 0,
      message: expect.stringContaining("No server URL configured"),
    });
    expect(mockFetch).not.toHaveBeenCalled();
  });

  it("throws a user-readable ApiError on network failure (INSTRUCTIONS.md §7)", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    mockFetch.mockRejectedValueOnce(new TypeError("Network request failed"));

    await expect(getHealth()).rejects.toMatchObject({
      status: 0,
      message: expect.stringContaining("Can't reach server"),
    });
  });

  it("refuses a successful answer that isn't the PPB server's, such as Metro's manifest", async () => {
    await setServerUrl("http://192.168.1.5:8081");
    await setToken("tok-123");
    mockFetch.mockResolvedValueOnce({ ok: true, status: 200, json: async () => METRO_MANIFEST });

    await expect(getWorkerMe()).rejects.toMatchObject({
      name: "ApiError",
      status: 0,
      message: NOT_PPB_SERVER,
    });
  });

  it("refuses a successful answer that isn't JSON at all, such as a web page", async () => {
    await setServerUrl("http://192.168.1.1");
    mockFetch.mockResolvedValueOnce({
      ok: true,
      status: 200,
      json: async () => {
        throw new SyntaxError("JSON Parse error: Unexpected character: <");
      },
    });

    await expect(getHealth()).rejects.toMatchObject({ status: 0, message: NOT_PPB_SERVER });
  });

  describe("logging what fetch really threw", () => {
    const globals = globalThis as unknown as { __DEV__: boolean };
    const wasDev = globals.__DEV__;
    let warn: jest.SpyInstance;

    beforeEach(() => {
      warn = jest.spyOn(console, "warn").mockImplementation(() => {});
    });
    afterEach(() => {
      warn.mockRestore();
      globals.__DEV__ = wasDev;
    });

    it("in development, logs the method, path and real error, never the token", async () => {
      globals.__DEV__ = true;
      await setServerUrl("http://192.168.1.5:8000");
      await setToken("secret-session-token");
      const real = new TypeError("Unsupported FormDataPart implementation");
      mockFetch.mockRejectedValueOnce(real);

      // The worker still sees only the plain message.
      await expect(answerConsent(3, false)).rejects.toMatchObject({
        status: 0,
        message: expect.stringContaining("Can't reach server"),
      });

      expect(warn).toHaveBeenCalledTimes(1);
      expect(warn).toHaveBeenCalledWith("[api] PUT /auth/worker/consent failed:", real);
      expect(JSON.stringify(warn.mock.calls) + String(warn.mock.calls[0][1])).not.toContain(
        "secret-session-token",
      );
    });

    it("in a release build, logs nothing", async () => {
      globals.__DEV__ = false;
      await setServerUrl("http://192.168.1.5:8000");
      mockFetch.mockRejectedValueOnce(new TypeError("Network request failed"));

      await expect(getHealth()).rejects.toMatchObject({ status: 0 });
      expect(warn).not.toHaveBeenCalled();
    });
  });

  it("surfaces a string `detail` from a non-2xx response (e.g. 400 bad image)", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 400,
      statusText: "Bad Request",
      json: async () => ({ detail: "Could not decode image 'x.jpg'." }),
    });

    await expect(getJobs()).rejects.toMatchObject({
      status: 400,
      message: "Could not decode image 'x.jpg'.",
    });
  });

  it("surfaces a FastAPI validation-error array `detail` (e.g. 422 bad job_category)", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 422,
      statusText: "Unprocessable Entity",
      json: async () => ({ detail: [{ msg: "field required" }] }),
    });

    await expect(getJobs()).rejects.toMatchObject({
      status: 422,
      message: "field required",
    });
  });

  it.each([
    [413, "The photo is too large. Take a new one and try again."],
    [502, "The server is busy. Try again in a minute."],
    [503, "The server is busy. Try again in a minute."],
    [504, "The server is busy. Try again in a minute."],
    [500, expect.stringMatching(/^Something went wrong on the server.*tell your supervisor\.$/)],
    [401, NOT_PPB_SERVER],
    [404, NOT_PPB_SERVER],
  ])("a %i without JSON says what to do, not the status code", async (status, message) => {
    await setServerUrl("https://ppb.example.com");
    mockFetch.mockResolvedValueOnce(failWithoutJson(status));

    await expect(getJobs()).rejects.toMatchObject({ name: "ApiError", status, message });
  });

  it("doesn't show the status text either, when there is one", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({ ...failWithoutJson(502), statusText: "Bad Gateway" });

    await expect(getJobs()).rejects.toMatchObject({
      message: "The server is busy. Try again in a minute.",
    });
  });

  it("shows plain words, never raw JSON, for an error body without the server's `detail`", async () => {
    await setServerUrl("https://ppb.example.com");
    mockFetch.mockResolvedValueOnce(fail(502, { error: { code: 502, reason: "backend_down" } }));

    await expect(getJobs()).rejects.toMatchObject({
      status: 502,
      message: "The server is busy. Try again in a minute.",
      code: undefined,
    });
  });
});

describe("getHealth / getJobs happy paths", () => {
  it("resolves the parsed HealthResponse on 200", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    const body = {
      status: "ok",
      model_loaded: true,
      model_name: "yolo26n",
      device: "cpu",
    };
    mockFetch.mockResolvedValueOnce({ ok: true, json: async () => body });

    await expect(getHealth()).resolves.toEqual(body);
    expect(mockFetch).toHaveBeenCalledWith(
      "http://192.168.1.5:8000/api/v1/health",
      undefined,
    );
  });

  it("resolves the flat job map from GET /jobs (NOT the job_categories shape in INSTRUCTIONS.md)", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    const body = { welder: { required: ["hardhat"], pending: ["boots"] } };
    mockFetch.mockResolvedValueOnce({ ok: true, json: async () => body });

    await expect(getJobs()).resolves.toEqual(body);
    expect(mockFetch).toHaveBeenCalledWith(
      "http://192.168.1.5:8000/api/v1/jobs",
      undefined,
    );
  });
});

describe("postComplianceCheck", () => {
  it("POSTs multipart form data with image and job_category to /compliance/check", async () => {
    await setServerUrl("http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: async () => ({
        verdict: "PASS",
        detections: [],
        missing_equipment: [],
        unverifiable_equipment: [],
      }),
    });

    await postComplianceCheck({
      imageUri: "file:///tmp/photo.jpg",
      jobCategory: "welder",
    });

    expect(mockFetch).toHaveBeenCalledTimes(1);
    const [url, init] = mockFetch.mock.calls[0];
    expect(url).toBe("http://192.168.1.5:8000/api/v1/compliance/check");
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
  });
});

describe("photo consent (docs/checks-api.md §5)", () => {
  const NOTICE = { version: 2, text: "Photos are kept…", training_question: "Can we also keep them?" };

  it("GET /auth/worker/consent with the worker token", async () => {
    await AsyncStorage.setItem("@ppb/server_url", "http://192.168.1.5:8000");
    await setToken("tok-123");
    mockFetch.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ notice: NOTICE, seen_version: 1, training: false, updated_at: null }) });

    const consent = await getConsent();

    expect(consent.notice.version).toBe(2);
    const [url, init] = mockFetch.mock.calls[0];
    expect(url).toBe("http://192.168.1.5:8000/api/v1/auth/worker/consent");
    expect((init?.headers as Record<string, string>).Authorization).toBe("Bearer tok-123");
  });

  it("PUT the answer as JSON: the version shown, and the training choice", async () => {
    await AsyncStorage.setItem("@ppb/server_url", "http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({ ok: true, status: 200, json: async () => ({ notice: NOTICE, seen_version: 2, training: true, updated_at: null }) });

    await answerConsent(2, true);

    const [, init] = mockFetch.mock.calls[0];
    expect(init?.method).toBe("PUT");
    expect(JSON.parse(String(init?.body))).toEqual({ version: 2, training: true });
    expect((init?.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("409 notice_changed keeps the current notice from the body, so the app can show it", async () => {
    await AsyncStorage.setItem("@ppb/server_url", "http://192.168.1.5:8000");
    mockFetch.mockResolvedValueOnce({
      ok: false,
      status: 409,
      json: async () => ({ detail: "The notice has changed.", code: "notice_changed", notice: NOTICE }),
    });

    const err = await answerConsent(1, false).catch((e: unknown) => e);

    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 409, code: "notice_changed", body: { notice: NOTICE } });
  });
});
