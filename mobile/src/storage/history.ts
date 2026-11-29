/**
 * Local on-device history of past compliance checks — Phase 4.
 *
 * INSTRUCTIONS.md §2: "past checks stored locally on-device (AsyncStorage):
 * timestamp, job, verdict. No backend persistence exists yet — do not
 * invent endpoints for it." The full check result is kept so the history
 * detail view can render the same breakdown as Result.
 *
 * Results only, never photos (docs/release-checklist.md §1): the app deletes
 * its copy of a photo once the check is over, so History has no photo to show.
 * Entries saved by an older build still name one; the first read deletes
 * those files and drops the field.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";

import type { ComplianceCheckResponse } from "../api/types";
import { deletePhotoCopy } from "./photos";

const HISTORY_KEY = "@ppb/history";

/** Oldest entries are dropped past this to keep AsyncStorage bounded. */
const MAX_ENTRIES = 100;

export interface HistoryEntry {
  /** Unique id for routing to the detail screen (timestamp isn't guaranteed unique). */
  id: string;
  result: ComplianceCheckResponse;
}

/** An entry as an older build stored it, with the path of its photo. */
type StoredEntry = HistoryEntry & { imageUri?: string };

/** Most-recent-first. Returns [] if nothing has been recorded yet or storage is corrupt. */
export async function getHistory(): Promise<HistoryEntry[]> {
  const raw = await AsyncStorage.getItem(HISTORY_KEY);
  if (!raw) return [];
  let stored: StoredEntry[];
  try {
    stored = JSON.parse(raw) as StoredEntry[];
  } catch {
    return [];
  }
  if (!stored.some((entry) => entry.imageUri !== undefined)) return stored;

  // Saved by an older build, with photos: delete them, once, and keep the results.
  const entries = stored.map(({ imageUri, ...entry }) => {
    deletePhotoCopy(imageUri);
    return entry;
  });
  await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(entries));
  return entries;
}

/** Prepends a new entry and persists, trimming to MAX_ENTRIES. Returns the updated list. */
export async function addHistoryEntry(result: ComplianceCheckResponse): Promise<HistoryEntry[]> {
  const existing = await getHistory();
  const entry: HistoryEntry = {
    id: `${result.timestamp}-${Math.random().toString(36).slice(2, 8)}`,
    result,
  };
  const updated = [entry, ...existing].slice(0, MAX_ENTRIES);
  await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(updated));
  return updated;
}
