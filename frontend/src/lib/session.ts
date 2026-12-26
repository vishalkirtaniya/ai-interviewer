const KEY = "ai-interviewer.active-round.v1";
const DRAFT_PREFIX = "ai-interviewer.answer.";
export type SavedRound = { interviewId: string; roundId: string };
export function getSavedRound(): SavedRound | null { if (typeof window === "undefined") return null; try { const raw = localStorage.getItem(KEY); return raw ? JSON.parse(raw) as SavedRound : null; } catch { return null; } }
export function saveRound(value: SavedRound) { localStorage.setItem(KEY, JSON.stringify(value)); }
export function clearRound() { localStorage.removeItem(KEY); }
export function getDraft(roundId: string, index: string) { return localStorage.getItem(`${DRAFT_PREFIX}${roundId}.${index}`) || ""; }
export function saveDraft(roundId: string, index: string, text: string) { localStorage.setItem(`${DRAFT_PREFIX}${roundId}.${index}`, text); }
export function clearDraft(roundId: string, index: string) { localStorage.removeItem(`${DRAFT_PREFIX}${roundId}.${index}`); }
