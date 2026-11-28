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
let offScriptDimTimer: number | null = null;
let branchHoldTimer: number | null = null;

const OFF_SCRIPT_DEBOUNCE_MS = 240; // FR-12: 200-300ms UI stabilizer before soft-dim
const BRANCH_HOLD_MS = 12000; // Keep continuous monologue script & branches steady for 12s of silence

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
  return `${p} ${l}`;
}

function finalizeTurnToListening(): void {
  clearOffScriptTimer();
  clearBranchHoldTimer();
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;
  emptyPrefixTriggeredForTurn = false;
  const finalText = combineScriptNoDup(store.snapshot.scriptPrefix, store.snapshot.lockedText);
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
      disconnected: "Mở ứng dụng Fluencieer Local Server để lấy mã 6 ký tự.",
      connecting: "Đang kết nối Local Server...",
      connected: "Đã kết nối Local Server (127.0.0.1).",
      degraded: "Mất kết nối Local Server — đang thử kết nối lại...",
    };
    store.patch({
      wsStatus: status,
      wsStatusMessage: reason ?? defaultMsg[status],
    });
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
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    const s = store.snapshot;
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
    // Whenever a locked branch is highlighted (even after chained follow-up branches reveal!),
    // ignore consumed echo snapshots so scriptPrefix never duplicates lockedText!
    if (store.snapshot.lockedText.length > 0 && msg.payload.echo_consumed) {
      return;
    }
    // Preserve active offScriptDimTimer so streaming interims don't starve the 240ms debounce;
    // clear lockedText when server folds post-lock continuation (echo_consumed=false).
    // Immediately reveal live script card if user started speaking from listening phase.
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      scriptPrefix: msg.payload.text,
      ...(store.snapshot.livePhase === "listening" && msg.payload.text.trim().length > 0
        ? { livePhase: "speaking_active" }
        : {}),
      ...(!msg.payload.echo_consumed && store.snapshot.lockedText
        ? { lockedText: "", lockedBranchId: null }
        : {}),
    });
    return;
  }

  if (msg.type === "voice.lock") {
    if (msg.payload.turn_epoch < store.snapshot.turnEpoch) return;
    clearOffScriptTimer();
    const nextReqId = msg.payload.next_request_id ?? null;
    // If server immediately chained follow-up branches, mark tier2Revealed=true so they appear right away
    tier2Revealed = nextReqId !== null;
    bufferedBranches = [];
    bufferedMode = "";
    lastTriggeredPrefix = null;
    store.patch({
      turnEpoch: msg.payload.turn_epoch,
      livePhase: "branch_locked",
      activeRequestId: nextReqId,
      branchesVisible: false,
      ...(typeof msg.payload.prefix === "string"
        ? { scriptPrefix: msg.payload.prefix }
        : {}),
      lockedBranchId: msg.payload.branch_id,
      lockedText: msg.payload.text,
      branchesDimmed: false,
    });
    armBranchHoldTimer();
    return;
  }

  if (msg.type === "branch.locked") {
    const nextReqId = msg.payload.next_request_id ?? null;
    const serverEpoch =
      typeof msg.payload.turn_epoch === "number"
        ? Math.max(store.snapshot.turnEpoch, msg.payload.turn_epoch)
        : store.snapshot.turnEpoch;
    if (nextReqId) {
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
    store.patch({ scriptPrefix: latestText });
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
    const msgVi =
      code === "STT_API_KEY_MISSING"
        ? "Chưa cấu hình GEMINI_API_KEY — đang ở chế độ giới hạn (phụ đề & phím 1/2/3 vẫn hoạt động)."
        : code === "STT_RATE_LIMITED_429"
          ? "Gemini Live STT đang giới hạn tần suất (429) — nhấn Thử lại hoặc dùng phím 1/2/3."
          : "Mất kết nối Gemini Live STT — đang ở chế độ giới hạn (phụ đề & phím 1/2/3 vẫn hoạt động).";
    store.patch({
      sttDegraded: msg.payload.degraded,
      sttDegradedMessage: msg.payload.degraded ? msgVi : "",
    });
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
    if (msg.payload.request_id !== store.snapshot.activeRequestId) return;
    if (msg.payload.cancelled || msg.payload.branches.length === 0) return;
    bufferedMode = msg.payload.mode;
    bufferedBranches = msg.payload.branches;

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

  if (msg.type === "opponent.translation") {
    store.patch({ opponentVi: msg.payload.text_vi });
    return;
  }
}

function lockBranch(branchIndex: 1 | 2 | 3): void {
  const s = store.snapshot;
  if (s.view !== "live" || !s.branchesVisible || s.livePhase === "branch_locked") return;
  const chosen = s.branches.find((b) => b.id === branchIndex) ?? s.branches[branchIndex - 1];
  if (!chosen) return;

  // Fold any previously locked phrase into continuous scriptPrefix before highlighting the newly locked branch
  const continuousPrefix = combineScriptNoDup(s.scriptPrefix, s.lockedText);

  // Clear in-flight request & hide key relay immediately so late partials/double-presses cannot race (D-09)
  clearOffScriptTimer();
  tier2Revealed = false;
  bufferedBranches = [];
  bufferedMode = "";
  lastTriggeredPrefix = null;

  wsClient.sendJson({
    type: "branch.lock",
    seq: wsClient.nextSeq(),
    payload: {
      branch_id: chosen.id,
      text: chosen.en,
      spoken_prefix: continuousPrefix,
    },
  });

  store.patch({
    turnEpoch: s.turnEpoch + 1,
    livePhase: "branch_locked",
    activeRequestId: null,
    branchesVisible: false,
    scriptPrefix: continuousPrefix,
    lockedBranchId: chosen.id,
    lockedText: chosen.en,
    branchesDimmed: false,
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

const inputPairCode = document.getElementById("input-pair-code") as HTMLInputElement;
const btnPairConnect = document.getElementById("btn-pair-connect") as HTMLButtonElement;
const btnRetryWs = document.getElementById("btn-retry-ws") as HTMLButtonElement;
const btnGrantMic = document.getElementById("btn-grant-mic") as HTMLButtonElement;
const btnStartLive = document.getElementById("btn-start-live") as HTMLButtonElement;
const btnBackSetup = document.getElementById("btn-back-setup") as HTMLButtonElement;
const btnToggleVi = document.getElementById("btn-toggle-vi") as HTMLButtonElement;
const btnRebind = document.getElementById("btn-rebind") as HTMLButtonElement;
const btnMicPill = document.getElementById("btn-mic-pill") as HTMLButtonElement;
const inputNotesFile = document.getElementById("input-notes-file") as HTMLInputElement;
const inputNotesText = document.getElementById("input-notes-text") as HTMLTextAreaElement;
const btnApplyNotes = document.getElementById("btn-apply-notes") as HTMLButtonElement;

btnPairConnect.addEventListener("click", () => {
  wsClient.connectWithPairingCode(inputPairCode.value);
});

inputPairCode.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter") {
    wsClient.connectWithPairingCode(inputPairCode.value);
  }
});

btnRetryWs.addEventListener("click", () => {
  if (!wsClient.isConnected) {
    wsClient.retryNow();
  } else if (store.snapshot.sttDegraded) {
    wsClient.sendJson({ type: "stt.retry", seq: wsClient.nextSeq(), payload: {} });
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
    wsClient.sendJson({ type: "stt.prewarm", seq: wsClient.nextSeq(), payload: {} });
  }
});

btnBackSetup.addEventListener("click", () => {
  store.patch({ view: "setup" });
});

btnToggleVi.addEventListener("click", () => {
  store.patch({ showViTranslation: !store.snapshot.showViTranslation });
});

btnRebind.addEventListener("click", () => {
  chrome.runtime.sendMessage({ type: "REBIND_MEET_TAB" } satisfies ExtensionMsg).catch(() => {});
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
        ccEnabled: p.ccEnabled,
        domDrift: p.domDrift,
        meetTabCount: p.meetTabCount ?? store.snapshot.meetTabCount,
      });
    } else {
      store.patch({
        inMeeting: p.inMeeting,
        micMuted: false,
        ccEnabled: p.ccEnabled,
        domDrift: p.domDrift,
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
    emptyPrefixTriggeredForTurn = false;
    // D-15: Opponent speaking clears stale user pause/locked turn (even when mic stays unmuted)
    if (store.snapshot.livePhase !== "listening" && !audioPipeline.isActivelySpeaking) {
      finalizeTurnToListening();
    }
    store.patch({
      opponentSpeaker: rawMsg.payload.speaker || "Đối phương",
      opponentEn: rawMsg.payload.text,
    });
    if (rawMsg.payload.isFinal) {
      wsClient.sendJson({
        type: "turn.opponent",
        payload: { text: rawMsg.payload.text },
      });
    }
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
    audioPipeline.setMeetMuted(true);
    void audioPipeline.stop();
    sendSessionEnd();
    inputNotesText.value = "";
    inputNotesFile.value = "";
    store.patch({
      view: "setup",
      inMeeting: false,
      micMuted: true,
      ccEnabled: false,
      domDrift: false,
      sttDegraded: false,
      sttDegradedMessage: "",
      turnEpoch: 0,
      notesText: "",
      vocabTerms: [],
      opponentSpeaker: "Đối phương",
      opponentEn: "Chờ phụ đề tiếng Anh từ Google Meet...",
      opponentVi: "",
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
