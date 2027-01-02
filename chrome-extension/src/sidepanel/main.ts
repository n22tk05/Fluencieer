/**
 * Side Panel Main Coordinator (main.ts).
 *
 * Hosts:
 * - LocalWsClient (ws://127.0.0.1:8765)
 * - AudioPipeline (AudioWorklet 16 kHz PCM16 + 2-tier local VAD Gate)
 * - StateStore + SidePanelRenderer (surgical DOM updates)
 * - Chrome runtime IPC (Meet state, opponent captions, 1/2/3 key relay, tab close teardown)
 */

import type { BranchOption, ExtensionMsg, WsServerMsg } from "../shared/protocol";
import { AudioPipeline } from "./audio-pipeline";
import { ConversationHistoryTracker, DEFAULT_OPPONENT_PLACEHOLDER } from "./history";
import { PrepControls } from "./prep-controls";
import { SidePanelRenderer } from "./renderer";
import {
  combineScriptNoDup,
  hasReadFullBranch,
  isProgressiveRevision,
  normWords,
} from "./script-utils";
import { StateStore } from "./state-store";
import { LocalWsClient } from "./ws-client";

const store = new StateStore();
const renderer = new SidePanelRenderer();
const historyTracker = new ConversationHistoryTracker(store);

let lastSyncedBranchesVisible = false;
let requestCounter = 0;
let tier2Revealed = false;
let bufferedBranches: BranchOption[] = [];
let bufferedMode = "";
let lastTriggeredPrefix: string | null = null;
let emptyPrefixTriggeredForTurn = false;
let lockedBranchConsumed = false;
let chainedBranchesReady = false;
let maxLockedExpectedWords = 0;
let offScriptDimTimer: number | null = null;
let branchHoldTimer: number | null = null;
let sttPauseFallbackTimer: number | null = null;
let sttDegradedGraceTimer: number | null = null;
let lockedCanonicalScript = "";
let endingLockScript = "";
let lastSttDeltaText = "";
let lastBranchesRequestId: string | null = null;
let lastPromotedRequestId: string | null = null;
const cachedTranslationsByReqId = new Map<string, Record<string, string>>();

function applyTranslationsMap(
  list: BranchOption[],
  map: Record<string, string> | undefined
): BranchOption[] {
  if (!map) return list;
  return list.map((b) => {
    const vi = map[String(b.id)];
    return typeof vi === "string" && vi.trim() ? { ...b, sub_vi: vi.trim() } : b;
  });
}

const OFF_SCRIPT_DEBOUNCE_MS = 240; // FR-12: 200-300ms UI stabilizer before soft-dim
const BRANCH_HOLD_MS = 12000; // Keep continuous monologue script & branches steady for 12s of silence
const STT_PAUSE_FALLBACK_MS = 1150; // Trigger branches if STT has no new words for 1.15s (immune to mic hiss/fan)
const STT_DEGRADED_GRACE_MS = 4000; // Hide transient 1.5s Gemini 1008 idle reconnects from flashing red banner

function clearOffScriptTimer(): void {
  if (offScriptDimTimer !== null) {
    window.clearTimeout(offScriptDimTimer);
    offScriptDimTimer = null;
  }
}

function clearBranchHoldTimer(): void {
  if (branchHoldTimer !== null) {
    window.clearTimeout(branchHoldTimer);
    branchHoldTimer = null;
  }
}

function clearSttPauseFallbackTimer(): void {
  if (sttPauseFallbackTimer !== null) {
    window.clearTimeout(sttPauseFallbackTimer);
    sttPauseFallbackTimer = null;
  }
}

function clearSttDegradedGraceTimer(): void {
  if (sttDegradedGraceTimer !== null) {
    window.clearTimeout(sttDegradedGraceTimer);
    sttDegradedGraceTimer = null;
  }
}

function dispatchPauseTrigger(spokenPrefix: string, revealImmediately: boolean): void {
  tier2Revealed = revealImmediately;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = spokenPrefix;
  requestCounter += 1;
  const requestId = `req-${Date.now()}-${requestCounter}`;
  store.patch({ activeRequestId: requestId });
  wsClient.sendJson({
    type: "pause.trigger",
    seq: wsClient.nextSeq(),
    payload: { request_id: requestId, spoken_prefix: spokenPrefix },
  });
}

function armSttPauseFallbackTimer(snapshotText: string): void {
  clearSttPauseFallbackTimer();
  if (store.snapshot.turnComplete) return;
  const trimmed = snapshotText.trim();
  if (!trimmed) return;
  sttPauseFallbackTimer = window.setTimeout(() => {
    sttPauseFallbackTimer = null;
    const s = store.snapshot;
    if (
      s.view !== "live" ||
      s.micMuted ||
      s.livePhase === "branch_locked" ||
      s.branchesVisible ||
      s.turnComplete
    ) {
      return;
    }
    const cur = s.scriptPrefix.trim();
    if (!cur || cur === lastTriggeredPrefix || !wsClient.isConnected) return;
    dispatchPauseTrigger(cur, true);
  }, STT_PAUSE_FALLBACK_MS);
}

function hasSpokenBeyondLockedBranch(liveScript: string, lockedBranch: string): boolean {
  const liveCount = normWords(liveScript).length;
  if (liveCount === 0) return false;
  // 1. User continued speaking in the same STT turn past the expected end of the locked branch (+2 words)
  if (maxLockedExpectedWords > 0 && liveCount >= maxLockedExpectedWords + 2) {
    return true;
  }
  // 2. STT started a fresh turn (short liveCount) AFTER user already finished reading the locked branch,
  // and the new words aren't just a tail echo of the locked branch itself!
  if (lockedBranchConsumed && lockedBranch.trim().length > 0) {
    const lockedSet = new Set(normWords(lockedBranch));
    const liveWords = normWords(liveScript);
    const nonLockedWords = liveWords.filter((w) => w.length >= 3 && !lockedSet.has(w));
    if (nonLockedWords.length >= 1) {
      return true;
    }
  }
  return false;
}

function finalizeTurnToListening(): void {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  clearSttPauseFallbackTimer();
  lastSttDeltaText = "";
  lastBranchesRequestId = null;
  lastPromotedRequestId = null;
  cachedTranslationsByReqId.clear();
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  emptyPrefixTriggeredForTurn = false;
  // STT is the Single Source of Truth — always record strictly what the user actually spoke!
  const finalText = store.snapshot.scriptPrefix.trim();
  lockedCanonicalScript = "";
  endingLockScript = "";
  lockedBranchConsumed = false;
  chainedBranchesReady = false;
  maxLockedExpectedWords = 0;
  if (finalText) {
    historyTracker.appendTurn("user", "Bạn", finalText);
  }
  wsClient.sendJson({
    type: "turn.end",
    seq: wsClient.nextSeq(),
    payload: { final_text: finalText || undefined },
  });
  store.patch({
    livePhase: "listening",
    activeRequestId: null,
    scriptPrefix: "",
    lockedText: "",
    lockedBranchId: null,
    lockedConsumedWords: 0,
    branches: [],
    nextBranchMode: "",
    nextBranches: [],
    nextRequestId: null,
    branchesVisible: false,
    branchesDimmed: false,
    proactiveReady: false,
    turnComplete: false,
  });
}

function promoteNextBranchesIfReady(): boolean {
  const s = store.snapshot;
  if (s.nextBranches.length === 0) return false;
  const promotedReqId = s.nextRequestId;
  const promoted = promotedReqId
    ? applyTranslationsMap(s.nextBranches, cachedTranslationsByReqId.get(promotedReqId))
    : s.nextBranches;
  const promotedMode = s.nextBranchMode || "INTENT-RAG";
  const isFactLocked = promotedMode.startsWith("FACT-LOCKED");
  bufferedBranches = promoted;
  bufferedMode = promotedMode;
  lastPromotedRequestId = promotedReqId;
  lastBranchesRequestId = promotedReqId;
  tier2Revealed = true;
  store.patch({
    branchMode: promotedMode,
    branches: promoted,
    activeRequestId: promotedReqId,
    nextBranchMode: "",
    nextBranches: [],
    nextRequestId: null,
    lockedText: "",
    lockedBranchId: null,
    lockedConsumedWords: 0,
    livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
    branchesVisible: true,
    branchesDimmed: false,
  });
  armBranchHoldTimer();
  return true;
}

function armBranchHoldTimer(): void {
  clearBranchHoldTimer();
  branchHoldTimer = window.setTimeout(() => {
    branchHoldTimer = null;
    if (store.snapshot.livePhase !== "listening") {
      finalizeTurnToListening();
    }
  }, BRANCH_HOLD_MS);
}

function foldLockedIntoPrefix(): string {
  const s = store.snapshot;
  const cleanPrefix = s.scriptPrefix.trim();
  if (s.lockedText) {
    store.patch({ lockedText: "", lockedBranchId: null });
  }
  return cleanPrefix;
}

function revealBufferedBranches(): void {
  if (bufferedBranches.length === 0) return;
  const isFactLocked = bufferedMode.startsWith("FACT-LOCKED");
  store.patch({
    branchMode: bufferedMode,
    branches: bufferedBranches,
    livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
    branchesVisible: true,
    branchesDimmed: false,
  });
  armBranchHoldTimer();
}

function syncBranchesVisibleToMeet(visible: boolean): void {
  if (visible === lastSyncedBranchesVisible) return;
  lastSyncedBranchesVisible = visible;
  const msg: ExtensionMsg = {
    type: "BRANCHES_VISIBLE",
    payload: { visible },
  };
  chrome.runtime.sendMessage(msg).catch(() => {});
}

function removeVocabTerm(term: string): void {
  const next = store.snapshot.vocabTerms.filter((t) => t !== term);
  store.patch({ vocabTerms: next });
  wsClient.sendJson({
    type: "vocab.update",
    seq: wsClient.nextSeq(),
    payload: { vocab: next },
  });
}

store.subscribe((state) => {
  renderer.render(state, removeVocabTerm);
  syncBranchesVisibleToMeet(state.view === "live" && state.branchesVisible);
});

const wsClient = new LocalWsClient({
  onStatusChange(status, reason) {
    const defaultMsg: Record<typeof status, string> = {
      disconnected: "Mở Fluencieer Local Server — tiện ích sẽ tự động kết nối.",
      connecting: "Đang kết nối Local Server...",
      connected: "Đã kết nối Local Server (127.0.0.1).",
      degraded: "Mất kết nối Local Server — đang thử kết nối lại...",
    };
    store.patch({
      wsStatus: status,
      wsStatusMessage: reason ?? defaultMsg[status],
    });
    if (status !== "connected") {
      prepControls.handleWsDisconnected();
    }
  },
  onMessage(msg: WsServerMsg) {
    handleServerMessage(msg);
  },
});

const audioPipeline = new AudioPipeline({
  onPcmFrame(pcm) {
    wsClient.sendBinary(pcm);
  },
  onSpeechStart() {
    clearBranchHoldTimer();
    chrome.runtime
      .sendMessage({ type: "VAD_SPEECH_START", payload: { ts: Date.now() } } satisfies ExtensionMsg)
      .catch(() => {});
    // Snapshot the latest unrecorded opponent caption into scrollable history right as user starts speaking
    const s = store.snapshot;
    if (historyTracker.isOpponentDirty && s.opponentEn && s.opponentEn !== DEFAULT_OPPONENT_PLACEHOLDER) {
      historyTracker.appendTurn("opponent", s.opponentSpeaker, s.opponentEn);
    }
    if (s.livePhase === "branch_locked") {
      // Keep in-flight or ready chained follow-up branches intact while user reads the locked branch
      return;
    }
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    if (s.livePhase === "listening") {
      store.patch({ livePhase: "speaking_active" });
    } else if (s.branchesVisible) {
      store.patch({ branchesDimmed: true });
    }
  },
  onSpeechResume() {
    clearBranchHoldTimer();
    const s = store.snapshot;
    const spoken = s.scriptPrefix.trim();
    if (s.livePhase === "branch_locked" || s.lockedText.length > 0) {
      // Do NOT clear bufferedBranches or activeRequestId while chained follow-up branches are streaming/ready
      wsClient.sendJson({
        type: "turn.user_delta",
        payload: { spoken_prefix: spoken },
      });
      return;
    }

    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    store.patch({
      activeRequestId: null,
      branchesDimmed: s.branchesVisible,
    });
    wsClient.sendJson({
      type: "turn.user_delta",
      payload: { spoken_prefix: spoken },
    });
  },
  onSpeculativePause() {
    if (!wsClient.isConnected || store.snapshot.view !== "live") return;
    // If the user already selected an ending branch (kết câu), never generate more branches for this turn
    if (store.snapshot.turnComplete) return;
    const snap = store.snapshot;
    if (snap.livePhase === "branch_locked") {
      const spokePastLock = hasSpokenBeyondLockedBranch(snap.scriptPrefix, snap.lockedText);
      // Case 1: User finished reading the locked branch and paused (without speaking a brand-new clause) ->
      // release #locked-cue-box and keep the already-displayed chained branches steady (0ms wait!)
      if (!spokePastLock && chainedBranchesReady && snap.branches.length > 0) {
        const isFactLocked = snap.branchMode.startsWith("FACT-LOCKED");
        chainedBranchesReady = false;
        lockedBranchConsumed = false;
        maxLockedExpectedWords = 0;
        store.patch({
          livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
          lockedText: "",
          lockedBranchId: null,
          lockedConsumedWords: 0,
          branchesVisible: true,
          branchesDimmed: false,
        });
        armBranchHoldTimer();
        return;
      }
      // If user already spoke new words beyond the locked branch (without matching a chained branch),
      // release the stale lock and fall through to dispatchPauseTrigger(spoken) so UI never stalls!
      if (spokePastLock) {
        chainedBranchesReady = false;
        lockedBranchConsumed = false;
        maxLockedExpectedWords = 0;
        store.patch({
          livePhase: snap.branchesVisible ? "speaking_pause_divergent" : "speaking_active",
          lockedText: "",
          lockedBranchId: null,
          lockedConsumedWords: 0,
        });
      } else {
        // Case 2: Look-ahead nextBranches fallback
        if (snap.nextBranches.length > 0) {
          promoteNextBranchesIfReady();
          return;
        }
        // Case 3: Chained generation is still in-flight -> let it finish and display immediately!
        if (snap.activeRequestId !== null) {
          tier2Revealed = true;
          return;
        }
      }
    }
    const spoken = foldLockedIntoPrefix();
    // Never overwrite fresh/in-flight chained branches for the exact same spoken prefix
    if (
      (store.snapshot.branchesVisible || store.snapshot.activeRequestId !== null) &&
      lastTriggeredPrefix !== null &&
      spoken === lastTriggeredPrefix
    ) {
      return;
    }
    // Never loop empty-prefix generation repeatedly during silence / ambient hum
    if (spoken.length === 0) {
      if (emptyPrefixTriggeredForTurn) {
        return;
      }
      emptyPrefixTriggeredForTurn = true;
    } else {
      emptyPrefixTriggeredForTurn = false;
    }
    dispatchPauseTrigger(spoken, false);
  },
  onRevealPause() {
    tier2Revealed = true;
    const snap = store.snapshot;
    if (snap.livePhase === "branch_locked") {
      const spokePastLock = hasSpokenBeyondLockedBranch(snap.scriptPrefix, snap.lockedText);
      if (!spokePastLock && chainedBranchesReady && snap.branches.length > 0) {
        const isFactLocked = snap.branchMode.startsWith("FACT-LOCKED");
        chainedBranchesReady = false;
        lockedBranchConsumed = false;
        maxLockedExpectedWords = 0;
        store.patch({
          livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
          lockedText: "",
          lockedBranchId: null,
          lockedConsumedWords: 0,
          branchesVisible: true,
          branchesDimmed: false,
        });
        armBranchHoldTimer();
        return;
      }
      if (!spokePastLock && snap.nextBranches.length > 0) {
        promoteNextBranchesIfReady();
        return;
      }
      if (!spokePastLock) {
        // Chained generation still streaming -> keep #locked-cue-box intact while #branch-rail populates
        return;
      }
    }
    revealBufferedBranches();
  },
  onTurnEnd() {
    const msg: ExtensionMsg = {
      type: "VAD_SPEECH_END",
      payload: { ts: Date.now() },
    };
    chrome.runtime.sendMessage(msg).catch(() => {});

    // If branches are visible or locked on screen, keep them readable for BRANCH_HOLD_MS (8s)
    // instead of wiping them away after only 1.65s of silence while the user is still reading!
    const s = store.snapshot;
    if (s.branchesVisible || s.livePhase === "branch_locked") {
      armBranchHoldTimer();
      return;
    }

    finalizeTurnToListening();
  },
  onMicError(errorName) {
    store.patch({ micGranted: false });
    if (errorName === "NotAllowedError") {
      chrome.runtime.sendMessage({ type: "REQUEST_MIC_PERMISSION" } satisfies ExtensionMsg).catch(() => {});
    }
  },
});

function handleServerMessage(msg: WsServerMsg): void {
  if (msg.type === "auth.ok") {
    // Reset turnEpoch on fresh connection/server restart & replay notes/vocab (D-16 / High #5)
    clearOffScriptTimer();
    store.patch({ turnEpoch: 0 });
    const notes = store.snapshot.notesText.trim();
    if (notes) {
      prepControls.notifyReplayingContext();
      wsClient.sendJson({
        type: "context.set",
        seq: wsClient.nextSeq(),
        payload: { notes },
      });
    } else if (store.snapshot.vocabTerms.length > 0) {
      wsClient.sendJson({
        type: "vocab.update",
        seq: wsClient.nextSeq(),
        payload: { vocab: store.snapshot.vocabTerms },
      });
    }
    wsClient.sendJson({
      type: "translation.toggle",
      seq: wsClient.nextSeq(),
      payload: { enabled: store.snapshot.showViTranslation },
    });
    if (store.snapshot.view === "live") {
      wsClient.sendJson({
        type: "stt.prewarm",
        seq: wsClient.nextSeq(),
        payload: { start_loopback: store.snapshot.loopbackEnabled },
      });
    }
    return;
  }

  if (msg.type === "context.ack") {
    // Authoritative server TF-IDF vocab list prevents client regex wipe (D-05)
    if (Array.isArray(msg.payload.vocab)) {
      store.patch({ vocabTerms: msg.payload.vocab });
    }
    prepControls.handleContextReady();
    return;
  }

  if (msg.type === "vocab.ack") {
    if (Array.isArray(msg.payload.vocab)) {
      store.patch({ vocabTerms: msg.payload.vocab });
    }
    return;
  }

  if (msg.type === "stt.delta") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    // STT is the Single Source of Truth: never overwrite scriptPrefix with locked cue cards.
    const cleanDelta = (msg.payload.live_text ?? msg.payload.text).trim();
    const incomingConsumed =
      typeof msg.payload.consumed_words === "number" ? msg.payload.consumed_words : 0;
    const isLocked = store.snapshot.livePhase === "branch_locked";
    // Server explicitly notified that the user finished reading the locked branch AND kept speaking
    // extra words (not yet matching a chained branch) -> release #locked-cue-box immediately while
    // keeping chained branches visible in #branch-rail so back-to-back voice.lock or pause.trigger never stalls!
    if (isLocked && msg.payload.lock_released) {
      const hasChainedInRail = store.snapshot.branches.length > 0;
      const isFactLocked = store.snapshot.branchMode.startsWith("FACT-LOCKED");
      lockedBranchConsumed = false;
      chainedBranchesReady = false;
      maxLockedExpectedWords = 0;
      store.patch({
        turnEpoch: msg.payload.turn_epoch,
        livePhase: hasChainedInRail
          ? isFactLocked
            ? "speaking_pause_fact_locked"
            : "speaking_pause_divergent"
          : "speaking_active",
        scriptPrefix: cleanDelta,
        lockedText: "",
        lockedBranchId: null,
        lockedConsumedWords: 0,
        branchesVisible: hasChainedInRail,
        proactiveReady: false,
        turnComplete: false,
      });
      if (cleanDelta && cleanDelta !== lastSttDeltaText) {
        lastSttDeltaText = cleanDelta;
        armSttPauseFallbackTimer(cleanDelta);
      }
      return;
    }
    const nextConsumed = isLocked
      ? Math.max(store.snapshot.lockedConsumedWords, incomingConsumed)
      : 0;
    if (
      isLocked &&
      store.snapshot.lockedText.length > 0 &&
      !lockedBranchConsumed &&
      (hasReadFullBranch(cleanDelta, store.snapshot.lockedText) ||
        nextConsumed >= store.snapshot.lockedText.trim().split(/\s+/).length)
    ) {
      lockedBranchConsumed = true;
    }
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      scriptPrefix: cleanDelta,
      lockedConsumedWords: nextConsumed,
      proactiveReady: false,
      turnComplete: false,
      ...(store.snapshot.livePhase === "listening" && cleanDelta.length > 0
        ? { livePhase: "speaking_active" }
        : {}),
    });
    if (cleanDelta && cleanDelta !== lastSttDeltaText) {
      lastSttDeltaText = cleanDelta;
      armSttPauseFallbackTimer(cleanDelta);
    }
    return;
  }

  if (msg.type === "voice.lock") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    clearOffScriptTimer();
    clearSttPauseFallbackTimer();
    lockedBranchConsumed = false;
    chainedBranchesReady = false;
    // Never treat normal sentence-ending punctuation (".") as turn_complete — only explicit server flag!
    const isEnding = Boolean(msg.payload.turn_complete);
    const nextReqId = isEnding ? null : (msg.payload.next_request_id ?? null);
    // Stream and reveal chained follow-up branches immediately below the pinned locked branch!
    tier2Revealed = !isEnding;
    bufferedBranches = [];
    bufferedMode = "";
    lastTriggeredPrefix = null;
    // Keep live scriptPrefix moving with user's voice; store canonical merged text for clean promotion later
    const basePrefix =
      typeof msg.payload.prefix === "string" && msg.payload.prefix.trim().length > 0
        ? msg.payload.prefix
        : lockedCanonicalScript || store.snapshot.scriptPrefix;
    lockedCanonicalScript =
      typeof msg.payload.display_script === "string" && msg.payload.display_script.trim().length > 0
        ? msg.payload.display_script
        : combineScriptNoDup(basePrefix, msg.payload.text);
    const liveWordsNow = normWords(store.snapshot.scriptPrefix).length;
    const lockedWordsCount = normWords(msg.payload.text).length;
    const alreadyConsumed = Math.max(0, msg.payload.consumed_words ?? 0);
    maxLockedExpectedWords =
      liveWordsNow + Math.max(0, lockedWordsCount - alreadyConsumed);
    endingLockScript = isEnding ? lockedCanonicalScript.trim() : "";
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      livePhase: "branch_locked",
      activeRequestId: nextReqId,
      nextRequestId: nextReqId,
      branches: [],
      nextBranches: [],
      nextBranchMode: "",
      branchesVisible: false,
      lockedBranchId: msg.payload.branch_id,
      lockedText: msg.payload.text,
      lockedConsumedWords: Math.max(0, msg.payload.consumed_words ?? 0),
      branchesDimmed: false,
      proactiveReady: false,
      turnComplete: isEnding,
    });
    armBranchHoldTimer();
    return;
  }

  if (msg.type === "branch.locked") {
    const nextReqId = msg.payload.next_request_id ?? null;
    const isTurnComplete = Boolean(msg.payload.turn_complete);
    const serverEpoch =
      typeof msg.payload.turn_epoch === "number"
        ? Math.max(store.snapshot.turnEpoch, msg.payload.turn_epoch)
        : store.snapshot.turnEpoch;
    if (isTurnComplete) {
      tier2Revealed = false;
      bufferedBranches = [];
      bufferedMode = "";
      chainedBranchesReady = false;
      store.patch({
        turnEpoch: serverEpoch,
        activeRequestId: null,
        branches: [],
        branchesVisible: false,
        turnComplete: true,
      });
    } else if (nextReqId) {
      tier2Revealed = true;
      bufferedBranches = [];
      bufferedMode = "";
      chainedBranchesReady = false;
      store.patch({
        turnEpoch: serverEpoch,
        activeRequestId: nextReqId,
        nextRequestId: nextReqId,
        nextBranches: [],
        nextBranchMode: "",
      });
    } else if (serverEpoch !== store.snapshot.turnEpoch) {
      store.patch({ turnEpoch: serverEpoch });
    }
    return;
  }

  if (msg.type === "on.script") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    // Reversible un-dim (FR-12): STT self-corrected back onto an offered branch
    clearOffScriptTimer();
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      scriptPrefix: msg.payload.text,
      branchesDimmed: false,
    });
    return;
  }

  if (msg.type === "off.script") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    const targetEpoch = msg.payload.turn_epoch;
    const latestText = msg.payload.text;
    // Update continuous script immediately so user sees accurate text from the off-script point onward
    endingLockScript = "";
    store.patch({ scriptPrefix: latestText, turnComplete: false });
    if (offScriptDimTimer === null) {
      offScriptDimTimer = window.setTimeout(() => {
        offScriptDimTimer = null;
        if (store.snapshot.turnEpoch !== targetEpoch) return;
        const snap = store.snapshot;
        chainedBranchesReady = false;
        lockedBranchConsumed = false;
        if (snap.livePhase === "branch_locked" && !snap.branchesVisible) {
          // Diverged while locked without visible follow-up branches -> switch to live speaking card cleanly
          store.patch({
            livePhase: "speaking_active",
            scriptPrefix: snap.scriptPrefix || latestText,
            lockedText: "",
            lockedBranchId: null,
            branches: [],
            branchesVisible: false,
            branchesDimmed: false,
          });
          return;
        }
        store.patch({
          scriptPrefix: snap.scriptPrefix || latestText,
          lockedText: "",
          lockedBranchId: null,
          branchesDimmed: snap.branchesVisible,
        });
      }, OFF_SCRIPT_DEBOUNCE_MS);
    }
    return;
  }

  if (msg.type === "stt.degraded") {
    const code = msg.payload.code;
    clearSttDegradedGraceTimer();
    if (!msg.payload.degraded) {
      store.patch({ sttDegraded: false, sttDegradedMessage: "" });
      return;
    }
    const msgVi =
      code === "STT_API_KEY_MISSING"
        ? "Chưa cấu hình GEMINI_API_KEY — đang ở chế độ giới hạn (phụ đề & phím 1/2/3 vẫn hoạt động)."
        : code === "STT_RATE_LIMITED_429"
          ? "Gemini Live STT đang giới hạn tần suất (429) — nhấn Thử lại hoặc dùng phím 1/2/3."
          : "Mất kết nối Gemini Live STT — đang ở chế độ giới hạn (phụ đề & phím 1/2/3 vẫn hoạt động).";
    // Transient 60s idle 1008 closes recover in ~1.5s; delay showing red banner by 4s to avoid UI flicker
    if (code === "STT_WS_CLOSED") {
      sttDegradedGraceTimer = window.setTimeout(() => {
        sttDegradedGraceTimer = null;
        store.patch({ sttDegraded: true, sttDegradedMessage: msgVi });
      }, STT_DEGRADED_GRACE_MS);
    } else {
      store.patch({ sttDegraded: true, sttDegradedMessage: msgVi });
    }
    return;
  }

  if (msg.type === "sidecar.status") {
    if (msg.payload.state === "unhealthy" || msg.payload.state === "exhausted") {
      store.patch({
        wsStatus: "degraded",
        wsStatusMessage: "Local LLM đang khởi động lại — phụ đề và phím 1/2/3 vẫn hoạt động.",
      });
    } else if (msg.payload.state === "recovered" && wsClient.isConnected) {
      store.patch({
        wsStatus: "connected",
        wsStatusMessage: "Local LLM đã khôi phục kết nối.",
      });
    }
    return;
  }

  if (msg.type === "branch.partial") {
    if (msg.payload.request_id !== store.snapshot.activeRequestId) return;
    const branchId = msg.payload.branch_id;
    if (branchId < 1 || branchId > 3) return;

    // Upsert by explicit branch_id and sort to avoid out-of-order sparse-array corruption
    const next = bufferedBranches.filter((b) => b.id !== branchId);
    const existing = bufferedBranches.find((b) => b.id === branchId);
    next.push(
      existing
        ? { ...existing, en: msg.payload.en }
        : {
            id: branchId,
            en: msg.payload.en,
            gloss: "...",
            speakable: true,
            speak_reason: "streaming",
          }
    );
    next.sort((a, b) => a.id - b.id);
    bufferedBranches = next;

    if (store.snapshot.livePhase === "branch_locked") {
      // Stream newly generated follow-up branches directly into #branch-rail below #locked-cue-box!
      store.patch({
        branches: bufferedBranches,
        branchesVisible: true,
        branchesDimmed: false,
      });
      return;
    }

    if (tier2Revealed) {
      revealBufferedBranches();
    }
    return;
  }

  if (msg.type === "branch.translations") {
    const reqId = msg.payload.request_id;
    const map = msg.payload.translations;
    if (!map || typeof map !== "object") return;

    cachedTranslationsByReqId.set(reqId, map);
    if (cachedTranslationsByReqId.size > 8) {
      const oldestKey = cachedTranslationsByReqId.keys().next().value;
      if (oldestKey !== undefined) {
        cachedTranslationsByReqId.delete(oldestKey);
      }
    }

    const snap = store.snapshot;
    const matchesNext = reqId === snap.nextRequestId;
    const matchesActive =
      reqId === snap.activeRequestId ||
      reqId === lastBranchesRequestId ||
      reqId === lastPromotedRequestId;

    if (matchesNext && snap.nextBranches.length > 0) {
      store.patch({ nextBranches: applyTranslationsMap(snap.nextBranches, map) });
    }
    if (matchesActive) {
      if (bufferedBranches.length > 0) {
        bufferedBranches = applyTranslationsMap(bufferedBranches, map);
      }
      if (snap.branches.length > 0) {
        store.patch({ branches: applyTranslationsMap(snap.branches, map) });
      }
    } else if (
      !matchesNext &&
      snap.branches.length > 0 &&
      snap.branches.every((b) => !b.sub_vi) &&
      (snap.activeRequestId === null || reqId === lastPromotedRequestId)
    ) {
      const hasMatchingId = snap.branches.some((b) => {
        const vi = map[String(b.id)];
        return typeof vi === "string" && vi.trim().length > 0;
      });
      if (hasMatchingId) {
        if (bufferedBranches.length > 0) {
          bufferedBranches = applyTranslationsMap(bufferedBranches, map);
        }
        store.patch({ branches: applyTranslationsMap(snap.branches, map) });
      }
    }
    return;
  }

  if (msg.type === "branch.result") {
    const isProactive = Boolean(msg.payload.proactive);
    if (!isProactive && msg.payload.request_id !== store.snapshot.activeRequestId) return;
    if (msg.payload.cancelled) return;
    const resolvedBranches = applyTranslationsMap(
      msg.payload.branches,
      cachedTranslationsByReqId.get(msg.payload.request_id)
    );
    if (isProactive) {
      // Only show proactive opening branches if user is not already mid-sentence
      if (audioPipeline.isActivelySpeaking || store.snapshot.scriptPrefix.trim().length > 0) {
        return;
      }
      if (resolvedBranches.length === 0) return;
      const isFactLocked = msg.payload.mode.startsWith("FACT-LOCKED");
      bufferedMode = msg.payload.mode;
      bufferedBranches = resolvedBranches;
      lastBranchesRequestId = msg.payload.request_id;
      tier2Revealed = true;
      store.patch({
        livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
        activeRequestId: msg.payload.request_id,
        branchMode: msg.payload.mode,
        branches: resolvedBranches,
        branchesVisible: true,
        branchesDimmed: false,
        proactiveReady: true,
        turnComplete: false,
      });
      return;
    }
    if (msg.payload.turn_complete && resolvedBranches.length === 0) {
      bufferedBranches = [];
      bufferedMode = msg.payload.mode;
      store.patch({
        branches: [],
        branchesVisible: false,
        branchesDimmed: false,
        turnComplete: true,
        lockedBranchId: null,
      });
      return;
    }
    if (resolvedBranches.length === 0) return;
    bufferedMode = msg.payload.mode;
    bufferedBranches = resolvedBranches;
    lastBranchesRequestId = msg.payload.request_id;
    store.patch({ turnComplete: false });

    if (msg.payload.chained) {
      // Record the exact chained prefix so subsequent silence doesn't re-trigger pause.trigger
      lastTriggeredPrefix =
        lockedCanonicalScript ||
        combineScriptNoDup(store.snapshot.scriptPrefix, store.snapshot.lockedText);
      chainedBranchesReady = true;
      // Display the new follow-up branches immediately in #branch-rail right underneath the pinned
      // locked branch (#locked-cue-box) so the user has 0ms wait during or right after reading!
      if (store.snapshot.livePhase === "branch_locked" && store.snapshot.lockedText.length > 0) {
        store.patch({
          branchMode: msg.payload.mode,
          branches: resolvedBranches,
          branchesVisible: true,
          branchesDimmed: false,
          nextBranchMode: "",
          nextBranches: [],
          nextRequestId: null,
        });
        armBranchHoldTimer();
        return;
      }
    }

    // Only reveal when user has finished reading the locked branch or paused (never flip mid-read!)
    if (tier2Revealed || store.snapshot.lockedText.length === 0) {
      if (msg.payload.chained && store.snapshot.lockedText) {
        store.patch({ lockedBranchId: null });
      }
      store.patch({ nextBranches: [], nextBranchMode: "", nextRequestId: null });
      revealBufferedBranches();
    }
    return;
  }

  if (msg.type === "opponent.caption") {
    emptyPrefixTriggeredForTurn = false;
    historyTracker.markOpponentDirty();
    if (store.snapshot.livePhase !== "listening" && !audioPipeline.isActivelySpeaking) {
      finalizeTurnToListening();
    }
    const speakerLabel =
      store.snapshot.opponentSpeaker && store.snapshot.opponentSpeaker !== "Đối phương"
        ? store.snapshot.opponentSpeaker
        : msg.payload.speaker || "Đối phương";
    const hints = Array.isArray(msg.payload.context_hints) ? msg.payload.context_hints : [];
    const isFreshTurn =
      !msg.payload.is_final && !isProgressiveRevision(store.snapshot.opponentEn, msg.payload.text);
    store.patch({
      opponentSpeaker: speakerLabel,
      opponentEn: msg.payload.text,
      ...(isFreshTurn ? { opponentVi: "", opponentHints: hints } : {}),
      ...(hints.length > 0 || msg.payload.is_final ? { opponentHints: hints } : {}),
    });
    if (msg.payload.is_final) {
      const topHint = hints[0];
      const hintSuffix = topHint ? ` (${topHint.label})` : "";
      historyTracker.appendTurn("opponent", speakerLabel, `${msg.payload.text}${hintSuffix}`);
    }
    return;
  }

  if (msg.type === "opponent.translation") {
    store.patch({ opponentVi: msg.payload.text_vi });
    return;
  }

  if (msg.type === "github.fetched") {
    prepControls.handleGithubFetched(msg.payload);
    return;
  }
}

function lockBranch(branchIndex: 1 | 2 | 3): void {
  const s = store.snapshot;
  if (s.view !== "live" || !s.branchesVisible || s.branches.length === 0) return;
  const chosen = s.branches.find((b) => b.id === branchIndex) ?? s.branches[branchIndex - 1];
  if (!chosen) return;

  // Pin chosen branch in #locked-cue-box below script and immediately generate chained follow-ups
  clearOffScriptTimer();
  clearSttPauseFallbackTimer();
  tier2Revealed = true;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  lockedBranchConsumed = false;
  chainedBranchesReady = false;
  lockedCanonicalScript = combineScriptNoDup(s.scriptPrefix, chosen.en);
  maxLockedExpectedWords = normWords(s.scriptPrefix).length + normWords(chosen.en).length;

  wsClient.sendJson({
    type: "branch.lock",
    seq: wsClient.nextSeq(),
    payload: {
      branch_id: chosen.id,
      text: chosen.en,
      spoken_prefix: s.scriptPrefix.trim(),
      is_ending: false,
    },
  });

  store.patch({
    livePhase: "branch_locked",
    activeRequestId: null,
    nextRequestId: null,
    branches: [],
    nextBranches: [],
    nextBranchMode: "",
    branchesVisible: false,
    lockedBranchId: chosen.id,
    lockedText: chosen.en,
    lockedConsumedWords: 0,
    branchesDimmed: false,
    proactiveReady: false,
    turnComplete: false,
  });
  armBranchHoldTimer();
}

function selectNextPreviewBranch(branchIndex: 1 | 2 | 3): void {
  if (!promoteNextBranchesIfReady()) return;
  lockBranch(branchIndex);
}

function sendSessionEnd(): void {
  wsClient.sendJson({
    type: "session.end",
    seq: wsClient.nextSeq(),
    payload: {},
  });
}

async function ensureMicAccess(): Promise<void> {
  const ok = await audioPipeline.start(store.snapshot.micMuted);
  store.patch({ micGranted: ok });
}

/* ---------------- Wire DOM Events ---------------- */

const btnRetryWs = document.getElementById("btn-retry-ws") as HTMLButtonElement;
const btnRefreshGates = document.getElementById("btn-refresh-gates") as HTMLButtonElement;
const btnGrantMic = document.getElementById("btn-grant-mic") as HTMLButtonElement;
const btnStartLive = document.getElementById("btn-start-live") as HTMLButtonElement;
const btnBackSetup = document.getElementById("btn-back-setup") as HTMLButtonElement;
const btnResetSession = document.getElementById("btn-reset-session") as HTMLButtonElement;
const btnToggleLoopback = document.getElementById("btn-toggle-loopback") as HTMLButtonElement;
const btnToggleVi = document.getElementById("btn-toggle-vi") as HTMLButtonElement;
const btnRebind = document.getElementById("btn-rebind") as HTMLButtonElement;
const btnMicPill = document.getElementById("btn-mic-pill") as HTMLButtonElement;
const prepControls = new PrepControls(store, wsClient);

function resetConversationView(notifyServer: boolean): void {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  clearSttPauseFallbackTimer();
  clearSttDegradedGraceTimer();
  lastSttDeltaText = "";
  lastBranchesRequestId = null;
  lastPromotedRequestId = null;
  cachedTranslationsByReqId.clear();
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  emptyPrefixTriggeredForTurn = false;
  historyTracker.reset();
  lockedBranchConsumed = false;
  chainedBranchesReady = false;
  maxLockedExpectedWords = 0;
  store.patch({
    opponentSpeaker: "Đối phương",
    opponentEn: DEFAULT_OPPONENT_PLACEHOLDER,
    opponentVi: "",
    opponentHints: [],
    conversationHistory: [],
    livePhase: "listening",
    activeRequestId: null,
    scriptPrefix: "",
    lockedText: "",
    lockedBranchId: null,
    lockedConsumedWords: 0,
    branches: [],
    nextBranchMode: "",
    nextBranches: [],
    nextRequestId: null,
    branchesVisible: false,
    branchesDimmed: false,
  });
  if (notifyServer && wsClient.isConnected) {
    wsClient.sendJson({ type: "session.reset", seq: wsClient.nextSeq(), payload: {} });
  }
}

btnRetryWs.addEventListener("click", () => {
  if (!wsClient.isConnected) {
    wsClient.retryNow();
  } else if (store.snapshot.sttDegraded) {
    wsClient.sendJson({ type: "stt.retry", seq: wsClient.nextSeq(), payload: {} });
  }
});

btnRefreshGates.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "QUERY_MEET_STATE" } satisfies ExtensionMsg).catch(() => {});
  if (!wsClient.isConnected) {
    wsClient.retryNow();
  }
});

btnGrantMic.addEventListener("click", () => {
  void ensureMicAccess();
});

btnMicPill.addEventListener("click", () => {
  if (!store.snapshot.micGranted) {
    void ensureMicAccess();
    return;
  }
  const nextMuted = !store.snapshot.micMuted;
  if (nextMuted) {
    audioPipeline.setMeetMuted(true);
    const snap = store.snapshot;
    if (snap.livePhase !== "listening" || snap.scriptPrefix.length > 0 || snap.lockedText.length > 0) {
      finalizeTurnToListening();
    } else {
      clearOffScriptTimer();
      clearBranchHoldTimer();
      clearSttPauseFallbackTimer();
      tier2Revealed = false;
      bufferedBranches = [];
      bufferedMode = "";
      lastTriggeredPrefix = null;
      emptyPrefixTriggeredForTurn = false;
    }
    store.patch({ micMuted: true });
    return;
  }

  store.patch({ micMuted: false });
  if (!audioPipeline.isRunning) {
    void audioPipeline.start(false).then((ok) => {
      store.patch({ micGranted: ok, ...(ok ? {} : { micMuted: true }) });
    });
  } else {
    audioPipeline.setMeetMuted(false);
  }
});

btnStartLive.addEventListener("click", () => {
  store.patch({ view: "live" });
  if (!audioPipeline.isRunning) {
    void ensureMicAccess();
  }
  if (wsClient.isConnected) {
    wsClient.sendJson({
      type: "stt.prewarm",
      seq: wsClient.nextSeq(),
      payload: { start_loopback: store.snapshot.loopbackEnabled },
    });
  }
});

btnBackSetup.addEventListener("click", () => {
  if (wsClient.isConnected) {
    wsClient.sendJson({ type: "loopback.stop", seq: wsClient.nextSeq(), payload: {} });
  }
  store.patch({ view: "setup" });
});

btnResetSession.addEventListener("click", () => {
  resetConversationView(true);
});

btnToggleLoopback.addEventListener("click", () => {
  const next = !store.snapshot.loopbackEnabled;
  store.patch({ loopbackEnabled: next });
  if (wsClient.isConnected) {
    wsClient.sendJson({
      type: next ? "loopback.start" : "loopback.stop",
      seq: wsClient.nextSeq(),
      payload: {},
    });
  }
});

btnToggleVi.addEventListener("click", () => {
  const next = !store.snapshot.showViTranslation;
  store.patch({ showViTranslation: next });
  if (wsClient.isConnected) {
    wsClient.sendJson({
      type: "translation.toggle",
      seq: wsClient.nextSeq(),
      payload: { enabled: next },
    });
  }
});

btnRebind.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "REBIND_MEET_TAB" } satisfies ExtensionMsg).catch(() => {});
});

for (const id of [1, 2, 3] as const) {
  const row = document.getElementById(`branch-row-${id}`);
  row?.addEventListener("click", () => lockBranch(id));
  const nextRow = document.getElementById(`next-branch-row-${id}`);
  nextRow?.addEventListener("click", () => selectNextPreviewBranch(id));
}

// Local Side Panel 1/2/3 shortcut support (protects inputs/textareas; never Space/Esc)
window.addEventListener("keydown", (ev: KeyboardEvent) => {
  if (ev.ctrlKey || ev.altKey || ev.metaKey || ev.shiftKey) return;
  if (ev.key !== "1" && ev.key !== "2" && ev.key !== "3") return;
  const tag = (ev.target as HTMLElement | null)?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (!store.snapshot.branchesVisible) return;
  ev.preventDefault();
  lockBranch(Number(ev.key) as 1 | 2 | 3);
});

/* ---------------- Chrome Runtime IPC ---------------- */

chrome.runtime.onMessage.addListener((rawMsg: ExtensionMsg, sender) => {
  // D-02: Accept ONLY background-routed messages (sender.tab === undefined) to prevent
  // MV3 double-delivery and unbound Meet tabs bypassing boundMeetTabId.
  if (sender.tab !== undefined) {
    return;
  }

  if (rawMsg.type === "MEET_STATE") {
    const p = rawMsg.payload;
    audioPipeline.setMeetMuted(p.micMuted);
    if (p.micMuted) {
      // D-08 / FR-3: Finalize active turn (send turn.end + clear script/branches) on Meet mute
      const snap = store.snapshot;
      if (snap.livePhase !== "listening" || snap.scriptPrefix.length > 0 || snap.lockedText.length > 0) {
        finalizeTurnToListening();
      } else {
        clearOffScriptTimer();
        clearBranchHoldTimer();
        tier2Revealed = false;
        bufferedBranches = [];
        bufferedMode = "";
        lastTriggeredPrefix = null;
        emptyPrefixTriggeredForTurn = false;
      }
      store.patch({
        inMeeting: p.inMeeting,
        micMuted: true,
        meetTabCount: p.meetTabCount ?? store.snapshot.meetTabCount,
      });
    } else {
      store.patch({
        inMeeting: p.inMeeting,
        micMuted: false,
        meetTabCount: p.meetTabCount ?? store.snapshot.meetTabCount,
      });
    }
    return;
  }

  if (rawMsg.type === "MEET_SPEECH_ACTIVITY") {
    if (store.snapshot.view === "live") {
      audioPipeline.notifyMeetSpeechActivity(rawMsg.payload.speaking);
    }
    return;
  }

  if (rawMsg.type === "CAPTION_UPDATE") {
    // Opponent transcript is sourced exclusively from Local CPU faster-whisper (`opponent.caption`).
    return;
  }

  if (rawMsg.type === "KEY_RELAY") {
    lockBranch(rawMsg.payload.branchIndex);
    return;
  }

  if (rawMsg.type === "MIC_PERMISSION_GRANTED") {
    void ensureMicAccess();
    return;
  }

  if (rawMsg.type === "MEET_TAB_CLOSED") {
    // D-17: Full FR-15 zero-retention teardown on Meet tab close
    clearOffScriptTimer();
    clearBranchHoldTimer();
    clearSttPauseFallbackTimer();
    lastBranchesRequestId = null;
    lastPromotedRequestId = null;
    cachedTranslationsByReqId.clear();
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    lastTriggeredPrefix = null;
    emptyPrefixTriggeredForTurn = false;
    historyTracker.reset();
    audioPipeline.setMeetMuted(true);
    void audioPipeline.stop();
    sendSessionEnd();
    prepControls.clearAll();
    store.patch({
      view: "setup",
      inMeeting: false,
      micMuted: true,
      sttDegraded: false,
      sttDegradedMessage: "",
      turnEpoch: 0,
      notesText: "",
      vocabTerms: [],
      opponentSpeaker: "Đối phương",
      opponentEn: DEFAULT_OPPONENT_PLACEHOLDER,
      opponentVi: "",
      opponentHints: [],
      conversationHistory: [],
      livePhase: "listening",
      activeRequestId: null,
      scriptPrefix: "",
      lockedText: "",
      lockedBranchId: null,
      branches: [],
      branchesVisible: false,
      branchesDimmed: false,
    });
  }
});

// Zero-retention teardown on Side Panel close
window.addEventListener("pagehide", () => {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  sendSessionEnd();
  void audioPipeline.stop();
  wsClient.disconnect();
});

// Auto-connect to Local Server immediately (0-click auth.auto via validated extension Origin)
wsClient.connectAuto();

// Initial Meet state query & auto-check existing one-time mic permission (FR-1)
chrome.runtime.sendMessage({ type: "QUERY_MEET_STATE" } satisfies ExtensionMsg).catch(() => {});
if (navigator.permissions?.query) {
  void navigator.permissions
    .query({ name: "microphone" as PermissionName })
    .then((status) => {
      if (status.state === "granted") {
        void ensureMicAccess();
      }
      status.onchange = () => {
        if (status.state === "granted") {
          void ensureMicAccess();
        } else {
          void audioPipeline.stop();
          store.patch({ micGranted: false });
        }
      };
    })
    .catch(() => {});
}
