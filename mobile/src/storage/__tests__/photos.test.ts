import { deletePhotoCopy, isOwnPhotoCopy, sweepPhotoCopies } from "../photos";

// The in-memory stand-in in mobile/__mocks__/expo-file-system.js.
// eslint-disable-next-line @typescript-eslint/no-require-imports
const { __files, __CACHE_URI } = require("expo-file-system") as { __files: Set<string>; __CACHE_URI: string };

const CAMERA = `${__CACHE_URI}Camera/`;
const PICKER = `${__CACHE_URI}ImagePicker/`;

beforeEach(() => __files.clear());

describe("the app's own photo copies (docs/release-checklist.md §1)", () => {
  it("are the files the camera and the image picker put in the cache", () => {
    expect(isOwnPhotoCopy(`${CAMERA}a.jpg`)).toBe(true);
    expect(isOwnPhotoCopy(`${PICKER}b.jpg`)).toBe(true);
    expect(isOwnPhotoCopy(`${CAMERA}with%20space.jpg`)).toBe(true);
  });

  it.each([
    ["a gallery original", "file:///storage/emulated/0/DCIM/Camera/original.jpg"],
    ["an Android content uri", "content://media/external/images/media/42"],
    ["another file in the cache", `${__CACHE_URI}other/file.jpg`],
    ["the cache folder itself", CAMERA],
    ["a path climbing out of the folder", `${CAMERA}../../secret.db`],
    ["a malformed uri", `${CAMERA}%E0%A4%A.jpg`],
  ])("aren't %s", (_name, uri) => {
    expect(isOwnPhotoCopy(uri)).toBe(false);
  });
});

describe("deletePhotoCopy", () => {
  it("deletes the app's copy", () => {
    __files.add(`${CAMERA}a.jpg`);
    deletePhotoCopy(`${CAMERA}a.jpg`);
    expect(__files.has(`${CAMERA}a.jpg`)).toBe(false);
  });

  it("never touches anything else, such as a gallery original", () => {
    const original = "file:///storage/emulated/0/DCIM/Camera/original.jpg";
    __files.add(original);
    deletePhotoCopy(original);
    expect(__files.has(original)).toBe(true);
  });

  it("is quiet when there's nothing to delete", () => {
    expect(() => deletePhotoCopy(`${CAMERA}gone.jpg`)).not.toThrow();
    expect(() => deletePhotoCopy(null)).not.toThrow();
    expect(() => deletePhotoCopy(undefined)).not.toThrow();
  });
});

describe("sweepPhotoCopies, at start-up", () => {
  it("deletes every copy left in the camera's and the picker's folders, and nothing else", () => {
    const other = `${__CACHE_URI}other/keep.json`;
    for (const uri of [`${CAMERA}1.jpg`, `${CAMERA}2.jpg`, `${PICKER}3.jpg`, other]) __files.add(uri);

    expect(sweepPhotoCopies()).toBe(3);
    expect([...__files]).toEqual([other]);
  });

  it("finds nothing to do when the folders don't exist", () => {
    expect(sweepPhotoCopies()).toBe(0);
  });
});
