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
  isEndingBranchText,
  isProgressiveRevision,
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
let offScriptDimTimer: number | null = null;
let branchHoldTimer: number | null = null;
let sttPauseFallbackTimer: number | null = null;
let sttDegradedGraceTimer: number | null = null;
let lockedCanonicalScript = "";
let endingLockScript = "";
let lastSttDeltaText = "";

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
    const cur = combineScriptNoDup(s.scriptPrefix, s.lockedText);
    if (!cur || cur === lastTriggeredPrefix || !wsClient.isConnected) return;
    dispatchPauseTrigger(cur, true);
  }, STT_PAUSE_FALLBACK_MS);
}

function finalizeTurnToListening(): void {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  clearSttPauseFallbackTimer();
  lastSttDeltaText = "";
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  emptyPrefixTriggeredForTurn = false;
  // ONLY promote locked branch text if the user actually finished reading the entire branch;
  // otherwise keep strictly what the user actually spoke!
  const finalText = lockedBranchConsumed && lockedCanonicalScript
    ? lockedCanonicalScript
    : store.snapshot.scriptPrefix.trim();
  lockedCanonicalScript = "";
  endingLockScript = "";
  lockedBranchConsumed = false;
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
    branches: [],
    branchesVisible: false,
    branchesDimmed: false,
    proactiveReady: false,
    turnComplete: false,
  });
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
  const combined = combineScriptNoDup(s.scriptPrefix, s.lockedText);
  if (s.lockedText) {
    store.patch({ scriptPrefix: combined, lockedText: "", lockedBranchId: null });
  }
  return combined;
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
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    if (s.livePhase === "listening") {
      store.patch({ livePhase: "speaking_active" });
    } else if (s.branchesVisible && s.livePhase !== "branch_locked") {
      store.patch({ branchesDimmed: true });
    }
  },
  onSpeechResume() {
    clearBranchHoldTimer();
    // Keep locked branch & continuous script intact while reading aloud or speaking continuously
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    const s = store.snapshot;
    if (s.livePhase === "branch_locked" || s.lockedText.length > 0) {
      const spoken = combineScriptNoDup(s.scriptPrefix, s.lockedText);
      wsClient.sendJson({
        type: "turn.user_delta",
        payload: { spoken_prefix: spoken },
      });
      return;
    }

    const spoken = foldLockedIntoPrefix();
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
    return;
  }

  if (msg.type === "context.ack" || msg.type === "vocab.ack") {
    // Authoritative server TF-IDF vocab list prevents client regex wipe (D-05)
    if (Array.isArray(msg.payload.vocab)) {
      store.patch({ vocabTerms: msg.payload.vocab });
    }
    return;
  }

  if (msg.type === "stt.delta") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    const liveSpoken = (msg.payload.live_text ?? msg.payload.text).trim();
    const canonicalText = msg.payload.text.trim();
    const hasLocked = store.snapshot.lockedText.length > 0;
    const serverReopened = Boolean(msg.payload.turn_reopened);
    const continuedPastEndingLock =
      store.snapshot.turnComplete &&
      !msg.payload.echo_consumed &&
      (serverReopened ||
        (canonicalText.length > 0 &&
          endingLockScript.length > 0 &&
          canonicalText !== endingLockScript));
    const continuesNewSentence =
      continuedPastEndingLock ||
      (!msg.payload.echo_consumed &&
        canonicalText.length > 0 &&
        !isEndingBranchText(canonicalText));

    if (hasLocked) {
      // ONLY overwrite scriptPrefix with the locked branch once the user has genuinely read ALL of it
      // (or the server confirmed the user spoke new words past the locked ending branch).
      if (
        continuedPastEndingLock ||
        (liveSpoken && hasReadFullBranch(liveSpoken, store.snapshot.lockedText))
      ) {
        lockedBranchConsumed = true;
        // If user kept speaking past a [KẾT CÂU] ending branch (e.g. "...connection. Sure, because..."),
        // keep the new clause from `canonicalText` and reopen `turnComplete` so branches fire again!
        const promoted = continuesNewSentence
          ? canonicalText
          : lockedCanonicalScript || combineScriptNoDup(liveSpoken, store.snapshot.lockedText);
        lockedCanonicalScript = "";
        const reopenTurn = store.snapshot.turnComplete && continuesNewSentence;
        if (reopenTurn) {
          endingLockScript = "";
        }
        store.patch({
          turnEpoch: msg.payload.turn_epoch,
          scriptPrefix: promoted,
          lockedText: "",
          lockedBranchId: null,
          proactiveReady: false,
          ...(reopenTurn ? { turnComplete: false, livePhase: "speaking_active" } : {}),
        });
        if (reopenTurn && promoted !== lastSttDeltaText) {
          lastSttDeltaText = promoted;
          armSttPauseFallbackTimer(promoted);
        }
        return;
      }
      if (msg.payload.echo_consumed) {
        if (liveSpoken) {
          store.patch({
            turnEpoch: msg.payload.turn_epoch,
            scriptPrefix: liveSpoken,
          });
        }
        return;
      }
      // User moved off-script without finishing the locked branch -> discard locked cue & follow user's real voice
      lockedBranchConsumed = false;
      lockedCanonicalScript = "";
    }

    const displayLive = liveSpoken || canonicalText;
    const cleanDelta = displayLive.trim();
    // If user finished a [KẾT CÂU] sentence (`turnComplete=true`) and immediately continues speaking
    // a new sentence, reopen the turn (even if STT places a '.' at the end of the new sentence!).
    const reopenedAfterLeadIn =
      store.snapshot.turnComplete &&
      (continuedPastEndingLock ||
        (!msg.payload.echo_consumed &&
          cleanDelta.length > 0 &&
          cleanDelta !== lastSttDeltaText &&
          !isEndingBranchText(cleanDelta)));
    if (reopenedAfterLeadIn) {
      endingLockScript = "";
    }

    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      scriptPrefix: displayLive,
      proactiveReady: false,
      ...(reopenedAfterLeadIn ? { turnComplete: false, livePhase: "speaking_active" } : {}),
      ...(store.snapshot.livePhase === "listening" && cleanDelta.length > 0
        ? { livePhase: "speaking_active" }
        : {}),
      ...(hasLocked ? { lockedText: "", lockedBranchId: null } : {}),
    });
    if (cleanDelta && cleanDelta !== lastSttDeltaText) {
      lastSttDeltaText = cleanDelta;
      if (!store.snapshot.turnComplete) {
        armSttPauseFallbackTimer(cleanDelta);
      }
    }
    return;
  }

  if (msg.type === "voice.lock") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    clearOffScriptTimer();
    clearSttPauseFallbackTimer();
    lockedBranchConsumed = false;
    const isEnding = Boolean(msg.payload.turn_complete) || isEndingBranchText(msg.payload.text);
    const nextReqId = isEnding ? null : (msg.payload.next_request_id ?? null);
    // If server immediately chained follow-up branches, mark tier2Revealed=true so they appear right away
    tier2Revealed = !isEnding && nextReqId !== null;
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
    endingLockScript = isEnding ? lockedCanonicalScript.trim() : "";
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      livePhase: "branch_locked",
      activeRequestId: nextReqId,
      branchesVisible: false,
      lockedBranchId: msg.payload.branch_id,
      lockedText: msg.payload.text,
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
      store.patch({ turnEpoch: serverEpoch, activeRequestId: nextReqId });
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

    if (tier2Revealed) {
      revealBufferedBranches();
    }
    return;
  }

  if (msg.type === "branch.result") {
    const isProactive = Boolean(msg.payload.proactive);
    if (!isProactive && msg.payload.request_id !== store.snapshot.activeRequestId) return;
    if (msg.payload.cancelled) return;
    if (isProactive) {
      // Only show proactive opening branches if user is not already mid-sentence
      if (audioPipeline.isActivelySpeaking || store.snapshot.scriptPrefix.trim().length > 0) {
        return;
      }
      if (msg.payload.branches.length === 0) return;
      const isFactLocked = msg.payload.mode.startsWith("FACT-LOCKED");
      bufferedMode = msg.payload.mode;
      bufferedBranches = msg.payload.branches;
      tier2Revealed = true;
      store.patch({
        livePhase: isFactLocked ? "speaking_pause_fact_locked" : "speaking_pause_divergent",
        activeRequestId: msg.payload.request_id,
        branchMode: msg.payload.mode,
        branches: msg.payload.branches,
        branchesVisible: true,
        branchesDimmed: false,
        proactiveReady: true,
        turnComplete: false,
      });
      return;
    }
    if (msg.payload.turn_complete && msg.payload.branches.length === 0) {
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
    if (msg.payload.branches.length === 0) return;
    bufferedMode = msg.payload.mode;
    bufferedBranches = msg.payload.branches;
    store.patch({ turnComplete: false });

    // Chained follow-up branches after branch.lock / voice.lock reveal immediately
    if (msg.payload.chained || tier2Revealed) {
      if (msg.payload.chained) {
        // Record the exact chained prefix (canonical if available) so subsequent silence doesn't re-trigger pause.trigger
        lastTriggeredPrefix =
          lockedCanonicalScript ||
          combineScriptNoDup(store.snapshot.scriptPrefix, store.snapshot.lockedText);
        if (store.snapshot.lockedText) {
          // Keep the locked phrase highlighted in scriptLocked while revealing the next 1-3 follow-up branches
          store.patch({ lockedBranchId: null });
        }
      }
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

  if (msg.type === "session.exported") {
    const blob = new Blob([msg.payload.content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = msg.payload.filename || "fluencieer-session.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    return;
  }

  if (msg.type === "github.fetched") {
    prepControls.handleGithubFetched(msg.payload);
    return;
  }
}

function lockBranch(branchIndex: 1 | 2 | 3): void {
  const s = store.snapshot;
  if (s.view !== "live" || !s.branchesVisible || s.livePhase === "branch_locked") return;
  const chosen = s.branches.find((b) => b.id === branchIndex) ?? s.branches[branchIndex - 1];
  if (!chosen) return;

  // Fold any previously locked phrase into continuous scriptPrefix before showing the new locked cue strip
  const continuousPrefix = lockedCanonicalScript || combineScriptNoDup(s.scriptPrefix, s.lockedText);
  lockedCanonicalScript = combineScriptNoDup(continuousPrefix, chosen.en);

  // Clear in-flight request & hide key relay immediately so late partials/double-presses cannot race (D-09)
  clearOffScriptTimer();
  clearSttPauseFallbackTimer();
  lockedBranchConsumed = false;
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;

  const isEnding = Boolean(chosen.is_ending) || isEndingBranchText(chosen.en);
  endingLockScript = isEnding ? combineScriptNoDup(continuousPrefix, chosen.en).trim() : "";

  wsClient.sendJson({
    type: "branch.lock",
    seq: wsClient.nextSeq(),
    payload: {
      branch_id: chosen.id,
      text: chosen.en,
      spoken_prefix: continuousPrefix,
      is_ending: isEnding,
    },
  });

  store.patch({
    turnEpoch: s.turnEpoch + 1,
    livePhase: "branch_locked",
    activeRequestId: null,
    branchesVisible: false,
    // Keep live scriptPrefix steady while user reads the locked cue strip underneath (no sudden overwrite!)
    lockedBranchId: chosen.id,
    lockedText: chosen.en,
    branchesDimmed: false,
    proactiveReady: false,
    turnComplete: isEnding,
  });
  armBranchHoldTimer();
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
const btnExportTxt = document.getElementById("btn-export-txt") as HTMLButtonElement;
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
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  emptyPrefixTriggeredForTurn = false;
  historyTracker.reset();
  lockedBranchConsumed = false;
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
    branches: [],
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

btnExportTxt.addEventListener("click", () => {
  if (wsClient.isConnected) {
    wsClient.sendJson({ type: "session.export", seq: wsClient.nextSeq(), payload: {} });
  }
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
  store.patch({
    showViTranslation: next,
    ...(!next ? { opponentVi: "" } : {}),
  });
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
