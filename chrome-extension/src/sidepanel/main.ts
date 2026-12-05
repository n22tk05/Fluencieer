/**
 * Side Panel Main Coordinator (main.ts).
 *
 * Hosts:
 * - LocalWsClient (ws://127.0.0.1:8765)
 * - AudioPipeline (AudioWorklet 16 kHz PCM16 + 2-tier local VAD Gate)
 * - StateStore + SidePanelRenderer (surgical DOM updates)
 * - Chrome runtime IPC (Meet state, opponent captions, 1/2/3 key relay, tab close teardown)
 */

import type {
  BranchOption,
  ExtensionMsg,
  SecretKeyName,
  SecretsStatusMap,
  WsServerMsg,
} from "../shared/protocol";
import { AudioPipeline } from "./audio-pipeline";
import { SidePanelRenderer } from "./renderer";
import { StateStore } from "./state-store";
import { LocalWsClient } from "./ws-client";

const store = new StateStore();
const renderer = new SidePanelRenderer();

let lastSyncedBranchesVisible = false;
let requestCounter = 0;
let tier2Revealed = false;
let bufferedBranches: BranchOption[] = [];
let bufferedMode = "";
let lastTriggeredPrefix: string | null = null;
let emptyPrefixTriggeredForTurn = false;
let lastRecordedOpponentKey = "";
let opponentCaptionDirty = false;
let lockedBranchConsumed = false;
let isFetchingGithub = false;
let offScriptDimTimer: number | null = null;
let branchHoldTimer: number | null = null;
let sttPauseFallbackTimer: number | null = null;
let sttDegradedGraceTimer: number | null = null;
let lockedCueFoldTimer: number | null = null;
let lockedCanonicalScript = "";
let lastSttDeltaText = "";

const OFF_SCRIPT_DEBOUNCE_MS = 240; // FR-12: 200-300ms UI stabilizer before soft-dim
const BRANCH_HOLD_MS = 12000; // Keep continuous monologue script & branches steady for 12s of silence
const LOCKED_CUE_FOLD_MS = 4500; // Promote locked cue onto scriptPrefix after user finishes reading or 4.5s
const STT_PAUSE_FALLBACK_MS = 1150; // Trigger branches if STT has no new words for 1.15s (immune to mic hiss/fan)
const STT_DEGRADED_GRACE_MS = 4000; // Hide transient 1.5s Gemini 1008 idle reconnects from flashing red banner
const MAX_HISTORY_TURNS = 40;
const DEFAULT_OPPONENT_PLACEHOLDER = "Đang lắng nghe đối phương qua Whisper (Local)...";

function normWords(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\u00c0-\u024f\u1e00-\u1eff']+/gi, " ")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
}

function isProgressiveRevision(prevText: string, nextText: string): boolean {
  const prevW = normWords(prevText);
  const nextW = normWords(nextText);
  if (prevW.length === 0 || nextW.length === 0) return false;
  if (prevW.join(" ") === nextW.join(" ")) return true;
  if (nextW.length < Math.max(1, prevW.length - 2)) return false;

  // 1. Strong leading prefix match (first >= 3 words identical -> same ongoing Meet CC turn)
  const prefixCheck = Math.min(3, prevW.length, nextW.length);
  if (prefixCheck >= 2 && prevW.slice(0, prefixCheck).join(" ") === nextW.slice(0, prefixCheck).join(" ")) {
    return true;
  }

  // 2. Order-tolerant multiset overlap in leading window (immune to 1-2 revised/deleted words!)
  const windowCounts = new Map<string, number>();
  const windowLen = Math.min(nextW.length, prevW.length + 5);
  for (let k = 0; k < windowLen; k++) {
    const w = nextW[k];
    if (w) windowCounts.set(w, (windowCounts.get(w) ?? 0) + 1);
  }
  let matched = 0;
  for (const pw of prevW) {
    const avail = windowCounts.get(pw) ?? 0;
    if (avail > 0) {
      matched += 1;
      windowCounts.set(pw, avail - 1);
    }
  }
  return matched / prevW.length >= 0.65;
}

function appendConversationTurn(role: "opponent" | "user", speaker: string, text: string): void {
  const cleaned = text.trim();
  if (!cleaned || cleaned === DEFAULT_OPPONENT_PLACEHOLDER) return;
  const cleanSpeaker = speaker.trim() || (role === "user" ? "Bạn" : "Đối phương");
  const normKey = `${cleanSpeaker.toLowerCase()}::${normWords(cleaned).join(" ")}`;

  // Never re-insert an opponent caption that was already recorded (even after a `Bạn:` turn!)
  if (role === "opponent") {
    if (normKey === lastRecordedOpponentKey) {
      opponentCaptionDirty = false;
      return;
    }
    lastRecordedOpponentKey = normKey;
    opponentCaptionDirty = false;
  }

  const prev = store.snapshot.conversationHistory;
  const last = prev[prev.length - 1];

  if (last && last.role === role && last.speaker.toLowerCase() === cleanSpeaker.toLowerCase()) {
    if (last.text.toLowerCase() === cleaned.toLowerCase()) {
      return;
    }
    // Same speaker revising/extending the same live Meet CC sentence -> update in-place (no duplicate rows!)
    if (isProgressiveRevision(last.text, cleaned)) {
      const updated = [...prev.slice(0, -1), { ...last, text: cleaned, ts: Date.now() }];
      store.patch({ conversationHistory: updated });
      return;
    }
  }

  const next = [...prev, { role, speaker: cleanSpeaker, text: cleaned, ts: Date.now() }];
  if (next.length > MAX_HISTORY_TURNS) {
    next.splice(0, next.length - MAX_HISTORY_TURNS);
  }
  store.patch({ conversationHistory: next });
}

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

function combineScriptNoDup(prefix: string, locked: string): string {
  const p = prefix.trim();
  const l = locked.trim();
  if (!p) return l;
  if (!l) return p;
  if (p.toLowerCase().endsWith(l.toLowerCase())) return p;
  // Normalize hyphens & punctuation so "...speech-to-text." + "speech to text..." never duplicates
  const pWords = normWords(p);
  const lRaw = l.split(/\s+/);
  const lNorm = lRaw.map((w) => w.toLowerCase().replace(/[^a-z0-9']+/g, ""));
  const pFlatTail = pWords.slice(-8).join("");
  for (let k = Math.min(5, lNorm.length); k >= 1; k--) {
    const leadFlat = lNorm.slice(0, k).join("");
    if (leadFlat.length >= 3 && pFlatTail.endsWith(leadFlat)) {
      const tail = lRaw.slice(k).join(" ").trim();
      return tail ? `${p} ${tail}` : p;
    }
  }
  return `${p} ${l}`;
}

function clearLockedCueFoldTimer(): void {
  if (lockedCueFoldTimer !== null) {
    window.clearTimeout(lockedCueFoldTimer);
    lockedCueFoldTimer = null;
  }
}

function foldLockedCueIntoScript(): void {
  clearLockedCueFoldTimer();
  const s = store.snapshot;
  if (!s.lockedText) return;
  const promoted = lockedCanonicalScript || combineScriptNoDup(s.scriptPrefix, s.lockedText);
  lockedCanonicalScript = "";
  store.patch({
    scriptPrefix: promoted,
    lockedText: "",
    lockedBranchId: null,
  });
}

function armLockedCueFoldTimer(delayMs = LOCKED_CUE_FOLD_MS): void {
  clearLockedCueFoldTimer();
  lockedCueFoldTimer = window.setTimeout(() => {
    lockedCueFoldTimer = null;
    foldLockedCueIntoScript();
  }, delayMs);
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

function isEndingBranchText(text: string): boolean {
  return /[.!?]["')\]]*$/.test(text.trim());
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
    tier2Revealed = true;
    bufferedBranches = [];
    bufferedMode = "";
    lastTriggeredPrefix = cur;
    requestCounter += 1;
    const requestId = `req-${Date.now()}-${requestCounter}`;
    store.patch({ activeRequestId: requestId });
    wsClient.sendJson({
      type: "pause.trigger",
      seq: wsClient.nextSeq(),
      payload: { request_id: requestId, spoken_prefix: cur },
    });
  }, STT_PAUSE_FALLBACK_MS);
}

function hasReadFullBranch(liveSpoken: string, lockedBranch: string): boolean {
  const lockedW = normWords(lockedBranch);
  const liveW = normWords(liveSpoken);
  if (lockedW.length === 0 || liveW.length < lockedW.length) return false;
  // Check trailing window of live speech proportional to the locked branch length
  const tailWindow = liveW.slice(-(lockedW.length + 5));
  const tailCounts = new Map<string, number>();
  for (const w of tailWindow) {
    tailCounts.set(w, (tailCounts.get(w) ?? 0) + 1);
  }
  let matched = 0;
  for (const lw of lockedW) {
    const avail = tailCounts.get(lw) ?? 0;
    if (avail > 0) {
      matched += 1;
      tailCounts.set(lw, avail - 1);
    }
  }
  const coverage = matched / lockedW.length;
  if (coverage < 0.75) return false;
  // Confirm user actually reached the end of the branch (last 1-2 words present near end of live speech)
  const endNeed = lockedW.slice(-Math.min(2, lockedW.length));
  const liveEnd = liveW.slice(-4);
  return endNeed.some((w) => liveEnd.includes(w));
}

function finalizeTurnToListening(): void {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  clearSttPauseFallbackTimer();
  clearLockedCueFoldTimer();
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
  lockedBranchConsumed = false;
  if (finalText) {
    appendConversationTurn("user", "Bạn", finalText);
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
      btnSaveGeminiKey.disabled = false;
      btnSaveGithubPat.disabled = false;
    }
    if (status !== "connected" && isFetchingGithub) {
      isFetchingGithub = false;
      btnFetchGithub.disabled = false;
      btnFetchGithub.textContent = "Tải GitHub";
      showGithubStatus(
        "err",
        "Mất kết nối Local Server khi đang tải GitHub — thử lại hoặc bấm Dán thủ công.",
        true
      );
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
    if (opponentCaptionDirty && s.opponentEn && s.opponentEn !== DEFAULT_OPPONENT_PLACEHOLDER) {
      appendConversationTurn("opponent", s.opponentSpeaker, s.opponentEn);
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
    // Never loop pause.trigger when branches are already visible for the exact same spoken prefix
    if (store.snapshot.branchesVisible && lastTriggeredPrefix !== null && spoken === lastTriggeredPrefix) {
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
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    lastTriggeredPrefix = spoken;
    requestCounter += 1;
    const requestId = `req-${Date.now()}-${requestCounter}`;
    store.patch({ activeRequestId: requestId });
    wsClient.sendJson({
      type: "pause.trigger",
      seq: wsClient.nextSeq(),
      payload: { request_id: requestId, spoken_prefix: spoken },
    });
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
    wsClient.sendJson({
      type: "secrets.status",
      seq: wsClient.nextSeq(),
      payload: {},
    });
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
    const hasLocked = store.snapshot.lockedText.length > 0;

    if (hasLocked) {
      // ONLY overwrite scriptPrefix with the locked branch once the user has genuinely read ALL of it;
      // otherwise strictly follow the user's real live spoken words!
      if (liveSpoken && hasReadFullBranch(liveSpoken, store.snapshot.lockedText)) {
        lockedBranchConsumed = true;
        const promoted = lockedCanonicalScript || combineScriptNoDup(liveSpoken, store.snapshot.lockedText);
        lockedCanonicalScript = "";
        store.patch({
          turnEpoch: msg.payload.turn_epoch,
          scriptPrefix: promoted,
          lockedText: "",
          lockedBranchId: null,
          proactiveReady: false,
        });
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

    const displayLive = liveSpoken || msg.payload.text;
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      scriptPrefix: displayLive,
      proactiveReady: false,
      ...(store.snapshot.livePhase === "listening" && displayLive.trim().length > 0
        ? { livePhase: "speaking_active" }
        : {}),
      ...(hasLocked ? { lockedText: "", lockedBranchId: null } : {}),
    });
    const cleanDelta = displayLive.trim();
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
        // Record the chained prefix so subsequent silence doesn't immediately re-trigger pause.trigger
        lastTriggeredPrefix = combineScriptNoDup(
          store.snapshot.scriptPrefix,
          store.snapshot.lockedText
        );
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
    opponentCaptionDirty = true;
    if (store.snapshot.livePhase !== "listening" && !audioPipeline.isActivelySpeaking) {
      finalizeTurnToListening();
    }
    const speakerLabel =
      store.snapshot.opponentSpeaker && store.snapshot.opponentSpeaker !== "Đối phương"
        ? store.snapshot.opponentSpeaker
        : msg.payload.speaker || "Đối phương";
    store.patch({
      opponentSpeaker: speakerLabel,
      opponentEn: msg.payload.text,
      ...(!msg.payload.is_final && !isProgressiveRevision(store.snapshot.opponentEn, msg.payload.text)
        ? { opponentVi: "" }
        : {}),
    });
    if (msg.payload.is_final) {
      appendConversationTurn("opponent", speakerLabel, msg.payload.text);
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
    isFetchingGithub = false;
    btnFetchGithub.disabled = false;
    btnFetchGithub.textContent = "Tải GitHub";
    const p = msg.payload;
    if (p.ok && typeof p.notes === "string") {
      inputNotesText.value = p.notes;
      inputGithubUrl.value = "";
      store.patch({
        notesText: p.notes,
        ...(Array.isArray(p.vocab) ? { vocabTerms: p.vocab } : {}),
      });
      const vocabCount = p.vocab_count ?? 0;
      if (p.kind === "issues_list" || p.kind === "pulls_list") {
        const count = p.issue_count ?? 0;
        const label = p.kind === "pulls_list" ? "PR" : "Issue";
        showGithubStatus("ok", `Đã tải ${count} ${label} · ${vocabCount} từ vựng.`, false);
      } else {
        const kindLabel = p.kind === "pr" ? "PR" : "Issue";
        const labelNum = p.number ? `${kindLabel} #${p.number}` : "GitHub";
        const comments = p.comment_count ?? 0;
        const subSuffix = (p.issue_count ?? 1) > 1 ? ` · ${(p.issue_count ?? 1) - 1} sub-issue` : "";
        showGithubStatus(
          "ok",
          `Đã tải ${labelNum} (${comments} bình luận${subSuffix} · ${vocabCount} từ vựng).`,
          false
        );
      }
    } else {
      showGithubStatus(
        "err",
        p.message_vi || "Không thể tải GitHub Issue/PR. Bấm Dán thủ công để nhập trực tiếp.",
        Boolean(p.fallback_paste ?? true)
      );
    }
    return;
  }

  if (msg.type === "secrets.status") {
    applySecretsStatus(msg.payload);
    return;
  }

  if (msg.type === "secrets.updated") {
    btnSaveGeminiKey.disabled = false;
    btnSaveGithubPat.disabled = false;
    if (msg.payload.status) {
      applySecretsStatus(msg.payload.status);
    }
    if (msg.payload.ok) {
      if (msg.payload.name === "gemini_api_key") {
        inputGeminiKey.value = "";
      } else if (msg.payload.name === "github_pat") {
        inputGithubPat.value = "";
      }
      showSecretsStatus("ok", msg.payload.message_vi || "Đã cập nhật key an toàn.");
    } else {
      showSecretsStatus("err", msg.payload.message_vi || "Không thể lưu API key.");
    }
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
const inputNotesFile = document.getElementById("input-notes-file") as HTMLInputElement;
const inputNotesText = document.getElementById("input-notes-text") as HTMLTextAreaElement;
const btnApplyNotes = document.getElementById("btn-apply-notes") as HTMLButtonElement;
const inputGithubUrl = document.getElementById("input-github-url") as HTMLInputElement;
const btnFetchGithub = document.getElementById("btn-fetch-github") as HTMLButtonElement;
const githubStatusRow = document.getElementById("github-status-row") as HTMLElement;
const githubStatusText = document.getElementById("github-status-text") as HTMLElement;
const btnGithubPasteFallback = document.getElementById("btn-github-paste-fallback") as HTMLButtonElement;
const secretsSummaryBadge = document.getElementById("secrets-summary-badge") as HTMLElement;
const badgeGeminiKey = document.getElementById("badge-gemini-key") as HTMLElement;
const badgeGithubPat = document.getElementById("badge-github-pat") as HTMLElement;
const inputGeminiKey = document.getElementById("input-gemini-key") as HTMLInputElement;
const inputGithubPat = document.getElementById("input-github-pat") as HTMLInputElement;
const btnSaveGeminiKey = document.getElementById("btn-save-gemini-key") as HTMLButtonElement;
const btnDelGeminiKey = document.getElementById("btn-del-gemini-key") as HTMLButtonElement;
const btnSaveGithubPat = document.getElementById("btn-save-github-pat") as HTMLButtonElement;
const btnDelGithubPat = document.getElementById("btn-del-github-pat") as HTMLButtonElement;
const secretsStatusMsg = document.getElementById("secrets-status-msg") as HTMLElement;

function showSecretsStatus(tone: "info" | "ok" | "err", text: string): void {
  secretsStatusMsg.dataset.tone = tone;
  secretsStatusMsg.setAttribute("role", tone === "err" ? "alert" : "status");
  secretsStatusMsg.textContent = text;
  secretsStatusMsg.classList.toggle("hidden", !text);
}

function renderSecretBadge(
  badgeEl: HTMLElement,
  delBtn: HTMLButtonElement,
  source: "keychain" | "env" | "none"
): void {
  badgeEl.dataset.state = source;
  badgeEl.textContent =
    source === "keychain" ? "Keychain ✓" : source === "env" ? ".env ✓" : "Chưa cài";
  delBtn.classList.toggle("hidden", source !== "keychain");
}

function applySecretsStatus(status: SecretsStatusMap): void {
  renderSecretBadge(badgeGeminiKey, btnDelGeminiKey, status.gemini_api_key.source);
  renderSecretBadge(badgeGithubPat, btnDelGithubPat, status.github_pat.source);
  const geminiReady = status.gemini_api_key.configured;
  secretsSummaryBadge.dataset.state = geminiReady ? status.gemini_api_key.source : "none";
  secretsSummaryBadge.textContent = geminiReady ? "Gemini ✓" : "Chưa có Key";
}

function submitSecretSave(name: SecretKeyName, inputEl: HTMLInputElement, saveBtn: HTMLButtonElement): void {
  const val = inputEl.value.trim();
  if (!val) {
    showSecretsStatus("err", "Vui lòng nhập giá trị API key trước khi lưu.");
    inputEl.focus();
    return;
  }
  if (!wsClient.isConnected) {
    showSecretsStatus("err", "Local Server chưa kết nối — không thể lưu vào Windows Keychain.");
    return;
  }
  saveBtn.disabled = true;
  showSecretsStatus("info", "Đang lưu vào Windows Credential Manager...");
  wsClient.sendJson({
    type: "secrets.set",
    seq: wsClient.nextSeq(),
    payload: { name, value: val },
  });
}

function submitSecretDelete(name: SecretKeyName): void {
  if (!wsClient.isConnected) {
    showSecretsStatus("err", "Local Server chưa kết nối.");
    return;
  }
  wsClient.sendJson({
    type: "secrets.delete",
    seq: wsClient.nextSeq(),
    payload: { name },
  });
}

function showGithubStatus(tone: "info" | "ok" | "err", text: string, showPasteFallback: boolean): void {
  githubStatusRow.dataset.tone = tone;
  githubStatusRow.setAttribute("role", tone === "err" ? "alert" : "status");
  githubStatusText.textContent = tone === "err" && text ? `Cảnh báo: ${text}` : text;
  githubStatusRow.classList.toggle("hidden", !text);
  btnGithubPasteFallback.classList.toggle("hidden", !showPasteFallback);
}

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
  lastRecordedOpponentKey = "";
  opponentCaptionDirty = false;
  lockedBranchConsumed = false;
  store.patch({
    opponentSpeaker: "Đối phương",
    opponentEn: DEFAULT_OPPONENT_PLACEHOLDER,
    opponentVi: "",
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

function triggerGithubFetch(): void {
  if (isFetchingGithub || btnFetchGithub.disabled) return;
  const url = inputGithubUrl.value.trim();
  if (!url) {
    showGithubStatus("err", "Vui lòng dán link GitHub Issue hoặc Pull Request.", false);
    inputGithubUrl.focus();
    return;
  }
  if (!wsClient.isConnected) {
    showGithubStatus(
      "err",
      "Local Server chưa kết nối — hãy mở server hoặc bấm Dán thủ công.",
      true
    );
    return;
  }
  isFetchingGithub = true;
  btnFetchGithub.disabled = true;
  btnFetchGithub.textContent = "Đang tải...";
  showGithubStatus("info", "Đang tải ngữ cảnh từ GitHub API...", false);
  wsClient.sendJson({
    type: "github.fetch",
    seq: wsClient.nextSeq(),
    payload: {
      url,
      existing_notes: inputNotesText.value.trim(),
    },
  });
}

btnFetchGithub.addEventListener("click", triggerGithubFetch);
inputGithubUrl.addEventListener("keydown", (ev: KeyboardEvent) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    triggerGithubFetch();
  }
});

btnSaveGeminiKey.addEventListener("click", () =>
  submitSecretSave("gemini_api_key", inputGeminiKey, btnSaveGeminiKey)
);
inputGeminiKey.addEventListener("keydown", (ev: KeyboardEvent) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    submitSecretSave("gemini_api_key", inputGeminiKey, btnSaveGeminiKey);
  }
});
btnDelGeminiKey.addEventListener("click", () => submitSecretDelete("gemini_api_key"));

btnSaveGithubPat.addEventListener("click", () =>
  submitSecretSave("github_pat", inputGithubPat, btnSaveGithubPat)
);
inputGithubPat.addEventListener("keydown", (ev: KeyboardEvent) => {
  if (ev.key === "Enter") {
    ev.preventDefault();
    submitSecretSave("github_pat", inputGithubPat, btnSaveGithubPat);
  }
});
btnDelGithubPat.addEventListener("click", () => submitSecretDelete("github_pat"));

btnGithubPasteFallback.addEventListener("click", () => {
  showGithubStatus("info", "Dán nội dung Issue/PR vào ô dưới rồi bấm Áp dụng ngữ cảnh.", false);
  inputNotesText.focus();
  if (navigator.clipboard?.readText) {
    void navigator.clipboard
      .readText()
      .then((clip) => {
        const cleaned = clip.trim();
        if (cleaned && !inputNotesText.value.trim()) {
          inputNotesText.value = cleaned;
          store.patch({ notesText: cleaned });
        }
      })
      .catch(() => {});
  }
});

inputNotesFile.addEventListener("change", () => {
  const file = inputNotesFile.files?.[0];
  if (!file) return;
  void file.text().then((text) => {
    inputNotesText.value = text;
    store.patch({ notesText: text });
  });
});

btnApplyNotes.addEventListener("click", () => {
  const notes = inputNotesText.value.trim();
  if (!notes) return;
  const quickTokens = Array.from(
    new Set(
      (notes.match(/\b(?:[A-Z]{2,6}-\d{1,6}|[A-Z]{2,8}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b/g) ?? [])
    )
  ).slice(0, 30);
  store.patch({ notesText: notes, vocabTerms: quickTokens });
  wsClient.sendJson({
    type: "context.set",
    seq: wsClient.nextSeq(),
    payload: { notes },
  });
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
    lastRecordedOpponentKey = "";
    opponentCaptionDirty = false;
    audioPipeline.setMeetMuted(true);
    void audioPipeline.stop();
    sendSessionEnd();
    inputNotesText.value = "";
    inputNotesFile.value = "";
    inputGithubUrl.value = "";
    inputGeminiKey.value = "";
    inputGithubPat.value = "";
    isFetchingGithub = false;
    btnFetchGithub.disabled = false;
    btnFetchGithub.textContent = "Tải GitHub";
    showGithubStatus("info", "", false);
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
