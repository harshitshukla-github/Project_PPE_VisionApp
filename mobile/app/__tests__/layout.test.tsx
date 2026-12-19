import AsyncStorage from "@react-native-async-storage/async-storage";
import { act, fireEvent, renderRouter, screen, waitFor } from "expo-router/testing-library";
import { Text } from "react-native";

import { router } from "expo-router";

import { useSession } from "../../src/context/SessionContext";
import SettingsScreen from "../settings";
import ChangePinScreen from "../change-pin";
import RootLayout from "../_layout";
import LoginScreen from "../login";
import { NOT_PPB_SERVER, clearToken, getToken, setToken } from "../../src/api/client";
import { METRO_MANIFEST, fail, failWithoutJson, mockRoutes, ok } from "../../src/testing/fixtures";

jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

const mockFetch = jest.fn();
// @ts-expect-error - test-only global fetch stub
global.fetch = mockFetch;

const ME = {
  worker: { worker_id: "W-0042", display_name: "Asha Verma" },
  must_change_pin: false,
  expires_at: "2026-10-16T03:12:00Z",
};

/** Stands in for Result: pressing it is a request answering 401 not_authenticated there. */
function ResultStub() {
  const { expireSession } = useSession();
  return <Text onPress={expireSession}>RESULT-STUB</Text>;
}

/**
 * The real root layout and the real Login / Change PIN / Settings screens, with
 * plain stand-ins for the camera-heavy tabs: this tests the routing gate only.
 */
async function renderApp() {
  return renderRouter(
    {
      _layout: RootLayout,
      login: LoginScreen,
      "change-pin": ChangePinScreen,
      "(tabs)/_layout": () => {
        const { Slot } = require("expo-router");
        return <Slot />;
      },
      "(tabs)/index": () => <Text>HOME-STUB</Text>,
      result: ResultStub,
      "history-detail": () => <Text>DETAIL-STUB</Text>,
      settings: SettingsScreen,
    },
    { initialUrl: "/" },
  );
}

let warn: jest.SpyInstance;

beforeEach(async () => {
  warn = jest.spyOn(console, "warn");
  await AsyncStorage.clear();
  await clearToken();
  mockFetch.mockReset();
  await AsyncStorage.setItem("@ppb/server_url", "http://192.168.1.5:8000");
});

afterEach(() => {
  // expo-router warns, once per link, about a guard's `redirectTo` that is a link and not a
  // route name. It will stop supporting those.
  const warnings = warn.mock.calls.map(([message]) => String(message));
  warn.mockRestore();
  expect(warnings.filter((message) => message.includes("redirectTo"))).toEqual([]);
});

describe("root layout sign-in gate (docs/auth-api.md §8)", () => {
  it("opens Login, not the app, when nobody is signed in", async () => {
    mockRoutes(mockFetch, { "/jobs": ok({}) });

    await renderApp();

    expect(await screen.findByPlaceholderText("W-0042")).toBeTruthy();
    expect(screen.queryByText("HOME-STUB")).toBeNull();
  });

  it("opens the app, not Login, for a saved token the server still accepts", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, { "/jobs": ok({}), "/auth/worker/me": ok(ME) });

    await renderApp();

    expect(await screen.findByText("HOME-STUB")).toBeTruthy();
    expect(screen.queryByPlaceholderText("W-0042")).toBeNull();
  });

  it("opens Change PIN first when the saved PIN is still the issued one", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, {
      "/jobs": ok({}),
      "/auth/worker/me": ok({ ...ME, must_change_pin: true }),
    });

    await renderApp();

    expect(await screen.findByText("Choose your own PIN")).toBeTruthy();
    expect(screen.queryByText("HOME-STUB")).toBeNull();
  });

  it("falls back to Login, saying the session ended, when the saved token has expired", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, {
      "/jobs": ok({}),
      "/auth/worker/me": fail(401, { detail: "expired", code: "not_authenticated" }),
    });

    await renderApp();

    expect(await screen.findByText("Your session ended. Sign in again.")).toBeTruthy();
    expect(screen.queryByText("HOME-STUB")).toBeNull();
  });

  it("opens Login with the reason, not a crash, when the server URL points at something else", async () => {
    // The phone test of 2026-12-13: the URL was Metro's port, and Metro answers every path
    // with "200" and its manifest. The app took that as the signed-in worker and crashed.
    await setToken("tok-123");
    mockRoutes(mockFetch, {
      "/jobs": ok(METRO_MANIFEST),
      "/auth/worker/me": ok(METRO_MANIFEST),
    });

    await renderApp();

    expect(await screen.findByText(NOT_PPB_SERVER)).toBeTruthy();
    expect(screen.getByPlaceholderText("W-0042")).toBeTruthy();
    expect(screen.queryByText("HOME-STUB")).toBeNull();
    // The sign-in is kept: once the URL is fixed, the next start finds it again.
    await expect(getToken()).resolves.toBe("tok-123");
  });

  it("keeps the sign-in when a wrong address answers 401, such as a router's login page", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, {
      "/jobs": failWithoutJson(401),
      "/auth/worker/me": failWithoutJson(401),
    });

    await renderApp();

    expect(await screen.findByText(NOT_PPB_SERVER)).toBeTruthy();
    expect(screen.queryByText("Your session ended. Sign in again.")).toBeNull();
    await expect(getToken()).resolves.toBe("tok-123");
  });

  it("moves from Login into the app as soon as sign-in succeeds", async () => {
    mockRoutes(mockFetch, {
      "/jobs": ok({}),
      "/auth/worker/login": ok({
        token: "tok-123",
        token_type: "bearer",
        expires_at: "2026-10-16T03:12:00Z",
        must_change_pin: false,
        worker: ME.worker,
      }),
    });
    await renderApp();
    const idField = await screen.findByPlaceholderText("W-0042");

    await fireEvent.changeText(idField, "W-0042");
    await fireEvent.changeText(screen.getByPlaceholderText("6 digits"), "482913");
    await act(async () => {
      await fireEvent.press(screen.getByRole("button", { name: "Sign in" }));
    });

    await waitFor(() => expect(screen.getByText("HOME-STUB")).toBeTruthy());
    expect(screen.queryByPlaceholderText("W-0042")).toBeNull();
  });

  it("goes to Login on logging out in Settings, with no way back into the app", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, {
      "/jobs": ok({}),
      "/auth/worker/me": ok(ME),
      "/auth/worker/logout": ok(),
    });
    const app = await renderApp();
    expect(await screen.findByText("HOME-STUB")).toBeTruthy();
    await act(async () => router.push("/settings"));

    await act(async () => {
      await fireEvent.press(await screen.findByTestId("logout-button"));
    });

    await waitFor(() => expect(app.getPathname()).toBe("/login"));
    expect(screen.getByPlaceholderText("W-0042")).toBeTruthy();
    expect(screen.queryByText("HOME-STUB")).toBeNull();
    expect(router.canGoBack()).toBe(false);
  });

  it("goes to Login when the session ends on a screen above the tabs, with no way back", async () => {
    await setToken("tok-123");
    mockRoutes(mockFetch, { "/jobs": ok({}), "/auth/worker/me": ok(ME) });
    const app = await renderApp();
    expect(await screen.findByText("HOME-STUB")).toBeTruthy();
    await act(async () => router.push("/result"));

    await act(async () => {
      await fireEvent.press(await screen.findByText("RESULT-STUB"));
    });

    expect(await screen.findByText("Your session ended. Sign in again.")).toBeTruthy();
    expect(app.getPathname()).toBe("/login");
    expect(screen.queryByText("RESULT-STUB")).toBeNull();
    expect(router.canGoBack()).toBe(false);
  });
});
