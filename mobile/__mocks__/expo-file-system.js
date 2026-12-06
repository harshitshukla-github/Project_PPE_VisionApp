// In-memory stand-in for expo-file-system (jest has no device file system).
// Node-module mocks next to node_modules apply automatically in every test.
// Only what the app uses: File (exists, delete, bytes), Directory (exists, list),
// Paths.cache, with uris like a phone's ("file:///…/cache/Camera/x.jpg").
// Tests add files with __files.add(uri) and check them with __files.has(uri);
// __contents.set(uri, Uint8Array) gives a file the bytes File.bytes() returns.
const files = new Set();
const contents = new Map();

const CACHE_URI = "file:///data/user/0/com.ppb.check/cache/";

/** Joins `new File(dir, "name")`-style parts into one uri. */
function join(parts) {
  return parts
    .map((part) => (typeof part === "string" ? part : part.uri))
    .reduce((left, right) => `${left.replace(/\/+$/, "")}/${right.replace(/^\/+/, "")}`);
}

class File {
  constructor(...parts) {
    this.uri = join(parts);
  }

  get exists() {
    return files.has(this.uri);
  }

  get name() {
    return this.uri.split("/").pop();
  }

  delete() {
    if (!files.has(this.uri)) throw new Error(`No file at ${this.uri}`);
    files.delete(this.uri);
    contents.delete(this.uri);
  }

  async bytes() {
    if (!files.has(this.uri)) throw new Error(`No file at ${this.uri}`);
    return contents.get(this.uri) ?? new Uint8Array();
  }
}

class Directory {
  constructor(...parts) {
    this.uri = `${join(parts).replace(/\/+$/, "")}/`;
  }

  get exists() {
    return [...files].some((uri) => uri.startsWith(this.uri));
  }

  list() {
    if (!this.exists) throw new Error(`No directory at ${this.uri}`);
    return [...files]
      .filter((uri) => uri.startsWith(this.uri) && !uri.slice(this.uri.length).includes("/"))
      .map((uri) => new File(uri));
  }
}

const Paths = {
  get cache() {
    return new Directory(CACHE_URI);
  },
};

module.exports = {
  File,
  Directory,
  Paths,
  __files: files,
  __contents: contents,
  __CACHE_URI: CACHE_URI,
};
