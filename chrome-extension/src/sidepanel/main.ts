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

function foldLockedIntoPrefix(): string {
  const s = store.snapshot;
  const combined = `${s.scriptPrefix} ${s.lockedText}`.trim();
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
    chrome.runtime
      .sendMessage({ type: "VAD_SPEECH_START", payload: { ts: Date.now() } } satisfies ExtensionMsg)
      .catch(() => {});
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    if (store.snapshot.branchesVisible && store.snapshot.livePhase !== "branch_locked") {
      store.patch({ branchesDimmed: true });
    }
  },
  onSpeechResume() {
    // Off-script barge-in after a pause: invalidate active request, fold locked text, soft-dim old branches
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    const spoken = foldLockedIntoPrefix();
    store.patch({
      activeRequestId: null,
      branchesDimmed: store.snapshot.branchesVisible,
    });
    wsClient.sendJson({
      type: "turn.user_delta",
      payload: { spoken_prefix: spoken },
    });
  },
  onSpeculativePause() {
    if (!wsClient.isConnected || store.snapshot.view !== "live") return;
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    requestCounter += 1;
    const requestId = `req-${Date.now()}-${requestCounter}`;
    const spoken = foldLockedIntoPrefix();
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
    tier2Revealed = false;
    bufferedBranches = [];
    bufferedMode = "";
    const msg: ExtensionMsg = {
      type: "VAD_SPEECH_END",
      payload: { ts: Date.now() },
    };
    chrome.runtime.sendMessage(msg).catch(() => {});

    const finalText = `${store.snapshot.scriptPrefix} ${store.snapshot.lockedText}`.trim();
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
  },
  onMicError(errorName) {
    store.patch({ micGranted: false });
    if (errorName === "NotAllowedError") {
      chrome.runtime.sendMessage({ type: "REQUEST_MIC_PERMISSION" } satisfies ExtensionMsg).catch(() => {});
    }
  },
});

function handleServerMessage(msg: WsServerMsg): void {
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

    if (tier2Revealed) {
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
  if (s.view !== "live" || !s.branchesVisible) return;
  const chosen = s.branches.find((b) => b.id === branchIndex) ?? s.branches[branchIndex - 1];
  if (!chosen) return;

  wsClient.sendJson({
    type: "branch.lock",
    seq: wsClient.nextSeq(),
    payload: {
      branch_id: chosen.id,
      text: chosen.en,
      spoken_prefix: s.scriptPrefix,
    },
  });

  store.patch({
    livePhase: "branch_locked",
    lockedBranchId: chosen.id,
    lockedText: chosen.en,
    branchesDimmed: false,
  });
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

btnRetryWs.addEventListener("click", () => wsClient.retryNow());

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

chrome.runtime.onMessage.addListener((rawMsg: ExtensionMsg) => {
  if (rawMsg.type === "MEET_STATE") {
    const p = rawMsg.payload;
    audioPipeline.setMeetMuted(p.micMuted);
    store.patch({
      inMeeting: p.inMeeting,
      micMuted: p.micMuted,
      ccEnabled: p.ccEnabled,
      domDrift: p.domDrift,
      meetTabCount: p.meetTabCount ?? store.snapshot.meetTabCount,
    });
    return;
  }

  if (rawMsg.type === "CAPTION_UPDATE") {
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
    audioPipeline.setMeetMuted(true);
    sendSessionEnd();
    store.patch({
      inMeeting: false,
      micMuted: true,
      ccEnabled: false,
      domDrift: false,
      livePhase: "listening",
      branches: [],
      branchesVisible: false,
    });
  }
});

// Zero-retention teardown on Side Panel close
window.addEventListener("pagehide", () => {
  sendSessionEnd();
  void audioPipeline.stop();
  wsClient.disconnect();
});

// Initial Meet state query
chrome.runtime.sendMessage({ type: "QUERY_MEET_STATE" } satisfies ExtensionMsg).catch(() => {});
