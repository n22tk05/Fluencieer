/**
 * Conversation history tracker for Side Panel (deduplicates live progressive captions).
 */

import { isProgressiveRevision, normWords } from "./script-utils";
import type { StateStore } from "./state-store";

export const DEFAULT_OPPONENT_PLACEHOLDER = "Đang lắng nghe đối phương...";
const MAX_HISTORY_TURNS = 40;

export class ConversationHistoryTracker {
  private lastRecordedOpponentKey = "";
  private opponentCaptionDirty = false;

  constructor(private readonly store: StateStore) {}

  markOpponentDirty(): void {
    this.opponentCaptionDirty = true;
  }

  get isOpponentDirty(): boolean {
    return this.opponentCaptionDirty;
  }

  reset(): void {
    this.lastRecordedOpponentKey = "";
    this.opponentCaptionDirty = false;
  }

  appendTurn(role: "opponent" | "user", speaker: string, text: string): void {
    const cleaned = text.trim();
    if (!cleaned || cleaned === DEFAULT_OPPONENT_PLACEHOLDER) return;
    const cleanSpeaker = speaker.trim() || (role === "user" ? "Bạn" : "Đối phương");
    const normKey = `${cleanSpeaker.toLowerCase()}::${normWords(cleaned).join(" ")}`;

    // Never re-insert an opponent caption that was already recorded (even after a `Bạn:` turn)
    if (role === "opponent") {
      if (normKey === this.lastRecordedOpponentKey) {
        this.opponentCaptionDirty = false;
        return;
      }
      this.lastRecordedOpponentKey = normKey;
      this.opponentCaptionDirty = false;
    }

    const prev = this.store.snapshot.conversationHistory;
    const last = prev[prev.length - 1];

    if (last && last.role === role && last.speaker.toLowerCase() === cleanSpeaker.toLowerCase()) {
      if (last.text.toLowerCase() === cleaned.toLowerCase()) {
        return;
      }
      if (isProgressiveRevision(last.text, cleaned)) {
        const updated = [...prev.slice(0, -1), { ...last, text: cleaned, ts: Date.now() }];
        this.store.patch({ conversationHistory: updated });
        return;
      }
    }

    const next = [...prev, { role, speaker: cleanSpeaker, text: cleaned, ts: Date.now() }];
    if (next.length > MAX_HISTORY_TURNS) {
      next.splice(0, next.length - MAX_HISTORY_TURNS);
    }
    this.store.patch({ conversationHistory: next });
  }
}
