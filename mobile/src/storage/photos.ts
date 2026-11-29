/**
 * The app's own copies of check photos, and deleting them (docs/release-checklist.md §1,
 * docs/privacy-check-brief.md: "On the worker's phone").
 *
 * The camera saves each photo in the app's cache, in a `Camera` folder, and the image picker
 * copies a picked photo into an `ImagePicker` folder there (expo-camera and expo-image-picker,
 * SDK 58, on iOS and Android). Those copies are the app's own. The phone keeps none of them
 * once a check is over: the server has the photo, and History keeps only the result.
 *
 * Only files in those two folders are ever deleted. A gallery original, or any other file,
 * is left alone whatever uri is passed in.
 *
 * Everything here is best-effort and never throws: a copy the operating system has already
 * cleared out of the cache is simply gone, and a check must never fail over a leftover file.
 */
import { Directory, File, Paths } from "expo-file-system";

/** The cache folders the camera and the image picker write to. */
const PHOTO_FOLDERS = ["Camera", "ImagePicker"] as const;

/** The folders' uris, decoded and ending in "/", so a photo's uri can be matched against them. */
function photoFolderUris(): string[] {
  return PHOTO_FOLDERS.map((name) => normalise(new Directory(Paths.cache, name).uri));
}

function normalise(uri: string): string {
  let decoded = uri;
  try {
    decoded = decodeURI(uri);
  } catch {
    // A malformed uri is compared as it is.
  }
  return decoded.endsWith("/") ? decoded : `${decoded}/`;
}

/** Is this one of the app's own photo copies, the only files it may delete? */
export function isOwnPhotoCopy(uri: string): boolean {
  let decoded = uri;
  try {
    decoded = decodeURI(uri);
  } catch {
    return false;
  }
  // No ".." tricks: a copy sits directly under one of the folders.
  if (decoded.includes("/../")) return false;
  return photoFolderUris().some((folder) => decoded.startsWith(folder) && decoded.length > folder.length);
}

/** Deletes the app's own copy of a photo. Anything else, such as a gallery original, is left alone. */
export function deletePhotoCopy(uri: string | null | undefined): void {
  if (!uri) return;
  try {
    if (!isOwnPhotoCopy(uri)) {
      // TEMP (#57 phone test): remove once iOS and Android are checked.
      if (__DEV__) console.log(`[photo-check] not the app's copy, left alone: ${uri} | cache: ${Paths.cache.uri}`);
      return;
    }
    const file = new File(uri);
    const existedBefore = file.exists;
    if (existedBefore) file.delete();
    // TEMP (#57 phone test): remove once iOS and Android are checked.
    if (__DEV__) {
      console.log(
        `[photo-check] ${uri.split("/").slice(-2).join("/")}: existed before ${existedBefore}, exists now ${new File(uri).exists}`,
      );
    }
  } catch {
    // Already gone, or the cache was cleared: nothing left to delete.
  }
}

/**
 * At start-up: deletes every photo copy left in the cache, for example by an app that was
 * closed on the Result screen or in the middle of a check. Nothing is on screen yet, so none
 * of them is in use. Returns how many it deleted.
 */
export function sweepPhotoCopies(): number {
  let deleted = 0;
  for (const name of PHOTO_FOLDERS) {
    try {
      const folder = new Directory(Paths.cache, name);
      if (!folder.exists) continue;
      for (const entry of folder.list()) {
        if (!(entry instanceof File)) continue;
        try {
          entry.delete();
          deleted += 1;
        } catch {
          // Gone already: leave it.
        }
      }
    } catch {
      // The folder can't be read: try again at the next start.
    }
  }
  // TEMP (#57 phone test): remove once iOS and Android are checked.
  if (__DEV__) console.log(`[photo-check] start-up sweep deleted ${deleted} | cache: ${Paths.cache.uri}`);
  return deleted;
}
