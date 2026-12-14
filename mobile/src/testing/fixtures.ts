import type { AuthState } from "../context/SessionContext";

/** Starts SessionProvider already signed in, so screen tests need no login round-trip. */
export const SIGNED_IN: AuthState = {
  kind: "signedIn",
  worker: { worker_id: "W-0042", display_name: "Test Worker" },
  mustChangePin: false,
};

export const SIGNED_OUT: AuthState = { kind: "signedOut" };

/** A fetch Response stand-in for a 2xx JSON answer. */
export function ok(body: unknown = {}) {
  return { ok: true, status: 200, json: async () => body };
}

/**
 * What Metro (Expo's development server) answers on every path, with "200": the app's
 * manifest, cut down. A server URL set to Metro's port gets this instead of the PPB server's
 * answers.
 */
export const METRO_MANIFEST = {
  id: "5b3c0e0a-0000-4000-8000-000000000000",
  createdAt: "2026-12-13T21:15:00.000Z",
  runtimeVersion: "exposdk:58.0.0",
  launchAsset: { key: "bundle", contentType: "application/javascript", url: "http://192.168.1.5:8081/entry.bundle" },
  assets: [],
  metadata: {},
  extra: {
    expoClient: { name: "mobile", slug: "mobile" },
    expoGo: { debuggerHost: "192.168.1.5:8081", packagerOpts: { dev: true } },
    scopeKey: "@anonymous/mobile",
  },
};

/** A fetch Response stand-in for a failed request, with the backend's error body. */
export function fail(status: number, body: Record<string, unknown>) {
  return { ok: false, status, json: async () => body };
}

/**
 * A failed request whose answer isn't JSON: the HTTPS proxy's own 413 or 502 (deploy/Caddyfile),
 * with no body, or another machine's web page. Over HTTPS there is no status text either.
 */
export function failWithoutJson(status: number) {
  return {
    ok: false,
    status,
    statusText: "",
    json: async (): Promise<unknown> => {
      throw new SyntaxError("JSON Parse error: Unexpected end of input");
    },
  };
}

type FakeResponse =
  | ReturnType<typeof ok>
  | ReturnType<typeof fail>
  | ReturnType<typeof failWithoutJson>
  | { ok: true; status: 204 };

export const noContent: FakeResponse = { ok: true, status: 204 };

/**
 * Answers fetch by URL ending, so a test doesn't depend on the order in which
 * SessionProvider's jobs request and the screen's own request happen. A
 * function value is called on every request, letting a test change its answer.
 */
export function mockRoutes(
  mockFetch: jest.Mock,
  routes: Record<string, FakeResponse | (() => FakeResponse)>,
): void {
  mockFetch.mockImplementation(async (url: string) => {
    for (const [suffix, response] of Object.entries(routes)) {
      if (url.endsWith(suffix)) {
        return typeof response === "function" ? response() : response;
      }
    }
    throw new TypeError(`Network request failed (no mock route for ${url})`);
  });
}
