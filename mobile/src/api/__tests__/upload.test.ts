/**
 * The check's photo upload works with either of SDK 58's `fetch` implementations, so it
 * doesn't depend on `EXPO_PUBLIC_USE_RN_FETCH` in an untracked mobile/.env
 * (docs/release-checklist.md §1).
 *
 * Jest's global FormData is Node's, which turns any object into "[object Object]". On a phone
 * it is React Native's, patched by Expo's runtime (expo/src/winter/runtime.native.ts), so these
 * tests build the form with that one, patched the same way.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";

import { photoPart, postComplianceCheck, setServerUrl } from "../client";

jest.mock("@react-native-async-storage/async-storage", () =>
  require("@react-native-async-storage/async-storage/jest/async-storage-mock"),
);

/* eslint-disable @typescript-eslint/no-require-imports */
// The in-memory stand-in in mobile/__mocks__/expo-file-system.js.
const { __files, __contents, __CACHE_URI } = require("expo-file-system") as {
  __files: Set<string>;
  __contents: Map<string, Uint8Array>;
  __CACHE_URI: string;
};
// The phone's FormData: React Native's, with Expo's patch, as at start-up. jest-expo swaps the
// patch for a no-op (jest-expo/src/preset/setup.js), so the real one is asked for by name.
const RNFormData = require("react-native/Libraries/Network/FormData").default as typeof FormData;
jest.requireActual("expo/src/winter/FormData").installFormDataPatch(RNFormData);
// What Expo's fetch, SDK 58's default, does with a FormData body.
const { convertFormDataAsync } = require("expo/src/winter/fetch/convertFormData") as {
  convertFormDataAsync: (form: FormData, boundary: string) => Promise<{ body: Uint8Array }>;
};
/* eslint-enable @typescript-eslint/no-require-imports */

const mockFetch = jest.fn();
// @ts-expect-error - test-only global fetch stub
global.fetch = mockFetch;

const SHOT = `${__CACHE_URI}Camera/shot.jpg`;
// A JPEG's first bytes, then a marker easy to find in the encoded body.
const PHOTO = new Uint8Array([0xff, 0xd8, 0xff, 0xe0, ...Array.from("PHOTO-BYTES", (c) => c.charCodeAt(0))]);

// The global FormData, swapped for the phone's one in each test.
const globals = globalThis as { FormData: typeof FormData };
const nodeFormData = globals.FormData;
beforeEach(async () => {
  globals.FormData = RNFormData;
  await AsyncStorage.clear();
  await setServerUrl("http://192.168.1.5:8000");
  mockFetch.mockReset();
  const answer = { verdict: "PASS", detections: [], missing_equipment: [], unverifiable_equipment: [] };
  mockFetch.mockResolvedValue({ ok: true, status: 200, json: async () => answer });
  __files.clear();
  __contents.clear();
  __files.add(SHOT);
  __contents.set(SHOT, PHOTO);
});
afterEach(() => {
  globals.FormData = nodeFormData;
});

/** The FormData postComplianceCheck sent. */
async function sentForm(): Promise<FormData> {
  await postComplianceCheck({ imageUri: SHOT, jobCategory: "welder" });
  const [, init] = mockFetch.mock.calls[0];
  return init.body as FormData;
}

it("builds a part with React Native's file fields and a bytes() reader for Expo's fetch", async () => {
  const part = photoPart(SHOT);

  expect(part).toMatchObject({ uri: SHOT, name: "photo.jpg", type: "image/jpeg" });
  await expect(part.bytes()).resolves.toEqual(PHOTO);
});

it("Expo's fetch (SDK 58's default) encodes the photo's bytes, named photo.jpg, as image/jpeg", async () => {
  // Before this change the photo part made this throw "Unsupported FormDataPart implementation".
  const { body } = await convertFormDataAsync(await sentForm(), "BOUNDARY");

  const text = Array.from(body, (byte) => String.fromCharCode(byte)).join("");
  expect(text).toContain('content-disposition: form-data; name="image"; filename="photo.jpg"');
  expect(text).toContain("content-type: image/jpeg");
  expect(text).toContain("\xff\xd8\xff\xe0PHOTO-BYTES");
  expect(text).toContain('content-disposition: form-data; name="job_category"\r\n\r\nwelder');
});

it("React Native's fetch (EXPO_PUBLIC_USE_RN_FETCH) still gets the file's uri, name and type", async () => {
  const form = (await sentForm()) as unknown as { getParts: () => Array<Record<string, unknown>> };

  const [image, job] = form.getParts();
  expect(image).toMatchObject({ fieldName: "image", uri: SHOT, name: "photo.jpg", type: "image/jpeg" });
  expect(image.headers).toMatchObject({
    "content-disposition": 'form-data; name="image"; filename="photo.jpg"',
    "content-type": "image/jpeg",
  });
  expect(job).toMatchObject({ fieldName: "job_category", string: "welder" });
});
