/**
 * Google Meet Content Script (content-meet.ts).
 *
 * Strict performance & reliability invariants:
 * - ZERO MutationObserver attached to `document.body` (fixes prototype CPU bug, < 3-5% CPU)
 * - Scoped ARIA-first MutationObserver strictly on `captionRegion` (childList+subtree+characterData,
 *   no attributes, 50ms/rAF coalescing) and Mic/CC buttons (attributes only, subtree: false)
 * - Supports English & Vietnamese Google Meet UI locales
 * - 3-layer self-caption filter:
 *   1. Multi-locale self labels ("You", "Bạn", "Me", "Tôi")
 *   2. Scraped self video tile name (`[data-self-name]`)
 *   3. `VAD_SPEECH_END` 1.8s suppression window from Side Panel
 * - Capture-phase `1/2/3` key relay ONLY when `branchesVisible === true` and focus is NOT editable
 * - Non-blocking DOM-drift detection when CC is active > 5s without a detectable caption region
 */

import type { ExtensionMsg } from "../shared/protocol";

const SELF_LABELS = new Set(["you", "bạn", "me", "tôi", "yourself"]);
const SELF_SUFFIX_RE = /\((?:you|bạn|me|tôi|yourself)\)\s*$/i;
const SELF_VAD_SUPPRESSION_MS = 1800;
const CAPTION_COALESCE_MS = 50;
const CAPTION_FINAL_SETTLE_MS = 950;
const DOM_DRIFT_THRESHOLD_MS = 5000;

const EXCLUDE_MENU_RE = /(settings|cài đặt|menu|more options|tùy chọn|device|thiết bị)/i;
const MIC_LABEL_RE = /(microphone|micrô|mic\b|tắt tiếng|bật tiếng)/i;
const MIC_MUTED_RE = /(turn on microphone|unmute|bật micrô|bật tiếng)/i;
const CC_LABEL_RE = /(captions|subtitles|phụ đề)/i;
const CC_ON_RE = /(turn off captions|tắt phụ đề)/i;

let branchesVisible = false;
let vadSpeechActive = false;
let lastVadSpeechEndTs = 0;
let ccActiveSinceTs: number | null = null;

let captionRegionEl: HTMLElement | null = null;
let micButtonEl: HTMLElement | null = null;
let ccButtonEl: HTMLElement | null = null;
let selfIndicatorEl: HTMLElement | null = null;

let captionObserver: MutationObserver | null = null;
let micObserver: MutationObserver | null = null;
let ccObserver: MutationObserver | null = null;
let selfVadObserver: MutationObserver | null = null;

let captionTimer: number | null = null;
let captionRafId: number | null = null;
let captionSettleTimer: number | null = null;
let lastEmittedCaptionKey = "";
let lastSelfCaptionKey = "";
let lastMeetVadEmitTs = 0;
let lastCommittedCaptionKey = "";
let pendingSettleCaption: { speaker: string; text: string } | null = null;
let lastStateSignature = "";

function isInActiveMeeting(): boolean {
  // Meet room URLs look like /abc-defg-hij
  return /^\/[a-z]{3}-[a-z]{4}-[a-z]{3}/i.test(window.location.pathname);
}

function findMicButton(): HTMLElement | null {
  // Prefer Google Meet's dedicated self-mic toggle button carrying data-is-muted
  const mutedButtons = document.querySelectorAll<HTMLElement>("button[data-is-muted][aria-label]");
  for (const btn of mutedButtons) {
    const label = btn.getAttribute("aria-label") ?? "";
    if (MIC_LABEL_RE.test(label) && !EXCLUDE_MENU_RE.test(label)) {
      return btn;
    }
  }
  const buttons = document.querySelectorAll<HTMLElement>("button[aria-label]");
  for (const btn of buttons) {
    const label = btn.getAttribute("aria-label") ?? "";
    if (MIC_LABEL_RE.test(label) && !EXCLUDE_MENU_RE.test(label)) {
      return btn;
    }
  }
  return null;
}

function findCcButton(): HTMLElement | null {
  const pressedButtons = document.querySelectorAll<HTMLElement>("button[aria-pressed][aria-label]");
  for (const btn of pressedButtons) {
    const label = btn.getAttribute("aria-label") ?? "";
    if (CC_LABEL_RE.test(label) && !EXCLUDE_MENU_RE.test(label)) {
      return btn;
    }
  }
  // Fallback: some Meet builds omit aria-pressed and toggle aria-label ("Turn on/off captions")
  const allButtons = document.querySelectorAll<HTMLElement>("button[aria-label]");
  for (const btn of allButtons) {
    const label = btn.getAttribute("aria-label") ?? "";
    if (CC_LABEL_RE.test(label) && !EXCLUDE_MENU_RE.test(label)) {
      return btn;
    }
  }
  return null;
}

function findCaptionRegion(): HTMLElement | null {
  // 1. ARIA-first: role="region" with Captions / Phụ đề label
  const regions = document.querySelectorAll<HTMLElement>("[role='region'][aria-label]");
  for (const el of regions) {
    const label = el.getAttribute("aria-label") ?? "";
    if (CC_LABEL_RE.test(label)) {
      return el;
    }
  }
  // 2. Non-button container carrying Captions / Phụ đề aria-label
  const labeled = document.querySelectorAll<HTMLElement>("div[aria-label], section[aria-label]");
  for (const el of labeled) {
    const label = (el.getAttribute("aria-label") ?? "").trim();
    if (/^(captions|subtitles|phụ đề)\b/i.test(label) && !EXCLUDE_MENU_RE.test(label)) {
      return el;
    }
  }
  // 3. Known Google Meet caption container fallbacks (safe because only queried when CC is ON)
  const fallback = document.querySelector<HTMLElement>(
    "[jsname='DSzRmc'], [jsname='tgaKEf'], .a4cQT, .iOzk7"
  );
  return fallback;
}

function readMicMuted(btn: HTMLElement | null): boolean {
  if (!btn) return true;
  const dataMuted = btn.getAttribute("data-is-muted");
  if (dataMuted === "true") return true;
  if (dataMuted === "false") return false;
  const label = btn.getAttribute("aria-label") ?? "";
  if (MIC_MUTED_RE.test(label)) return true;
  const pressed = btn.getAttribute("aria-pressed");
  if (pressed === "true") return true;
  return false;
}

function readCcEnabled(btn: HTMLElement | null): boolean {
  if (!btn) return false;
  const pressed = btn.getAttribute("aria-pressed");
  if (pressed === "true") return true;
  if (pressed === "false") return false;
  const label = btn.getAttribute("aria-label") ?? "";
  return CC_ON_RE.test(label);
}

function getSelfDisplayName(): string {
  const selfEl = document.querySelector<HTMLElement>("[data-self-name]");
  return (selfEl?.getAttribute("data-self-name") ?? "").trim().toLowerCase();
}

function isSelfSpeakerLabel(speaker: string): boolean {
  const norm = speaker.trim().toLowerCase();
  if (norm && (SELF_LABELS.has(norm) || SELF_SUFFIX_RE.test(norm))) {
    return true;
  }
  const selfName = getSelfDisplayName();
  if (selfName && norm && norm === selfName) {
    return true;
  }
  return false;
}

function isSelfCaption(speaker: string): boolean {
  if (isSelfSpeakerLabel(speaker)) {
    return true;
  }
  // Scope VAD suppression ONLY to unlabeled/generic captions ("Partner" or empty);
  // never block an explicitly named opponent speaker (fixes 5.3s opponent blackout).
  const norm = speaker.trim().toLowerCase();
  const isUnlabeled = !norm || norm === "partner" || norm === "đối phương";
  if (isUnlabeled && (vadSpeechActive || Date.now() - lastVadSpeechEndTs <= SELF_VAD_SUPPRESSION_MS)) {
    return true;
  }
  return false;
}

function emitMeetSpeechActivity(source: "self_caption" | "self_tile"): void {
  if (readMicMuted(micButtonEl)) return;
  const now = Date.now();
  // Throttle self_tile attribute pulses to 100ms; self_caption always emits immediately on text change
  if (source === "self_tile" && now - lastMeetVadEmitTs < 100) return;
  lastMeetVadEmitTs = now;
  const msg: ExtensionMsg = {
    type: "MEET_SPEECH_ACTIVITY",
    payload: { speaking: true, source, ts: now },
  };
  chrome.runtime.sendMessage(msg).catch(() => {});
}

function findSelfSpeakingIndicator(): HTMLElement | null {
  // Locate the self video tile's 3-bar audio activity indicator (Google Meet's own WebRTC VAD UI)
  const selfNameEl = document.querySelector<HTMLElement>("[data-self-name]");
  const selfTile = selfNameEl?.closest<HTMLElement>("[data-participant-id], [jscontroller]");
  if (selfTile) {
    const wave = selfTile.querySelector<HTMLElement>(
      "[jsname='l31hce'], .gjg47c, .IisKdb, .S7urwe, [data-speaking]"
    );
    if (wave) return wave;
  }
  // Fallback: audio wave next to the Mic button
  const micWrap = micButtonEl?.parentElement;
  if (micWrap) {
    const wave = micWrap.querySelector<HTMLElement>(".IisKdb, .S7urwe, [jsname='l31hce']");
    if (wave) return wave;
  }
  return null;
}

function extractCleanLines(el: HTMLElement): string[] {
  // Clone-free text walk skipping buttons/icons/settings controls inside Meet's caption region
  const lines: string[] = [];
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  let node = walker.nextNode();
  while (node) {
    const parent = node.parentElement;
    if (parent && !parent.closest("button, [role='button'], [role='menu'], svg, style, script")) {
      const text = (node.textContent ?? "").trim();
      if (text) {
        lines.push(text);
      }
    }
    node = walker.nextNode();
  }
  return lines;
}

function extractLatestCaption(region: HTMLElement): { speaker: string; text: string } | null {
  // 1. Prefer Google Meet's per-speaker caption turn blocks (bottom-most turn = latest speaker)
  const turnSelectors = ".nMcdL, .TBMuR, [jscontroller][data-self-name], [jsname='YSxPC'] > div";
  const turnBlocks = Array.from(region.querySelectorAll<HTMLElement>(turnSelectors)).filter(
    (el) => !el.closest("button, [role='button']") && extractCleanLines(el).length > 0
  );

  if (turnBlocks.length > 0) {
    // Walk from the bottom-most turn upward so a self-caption doesn't mask a recent opponent line
    for (let i = turnBlocks.length - 1; i >= 0; i--) {
      const block = turnBlocks[i];
      if (!block) continue;
      const lines = extractCleanLines(block);
      if (lines.length >= 2) {
        return {
          speaker: lines[0] ?? "Partner",
          text: lines.slice(1).join(" ").trim(),
        };
      }
      if (lines.length === 1) {
        return { speaker: "Partner", text: lines[0] ?? "" };
      }
    }
  }

  // 2. Generic fallback: inspect non-button child blocks inside the caption region
  const blocks = Array.from(region.children).filter(
    (child): child is HTMLElement =>
      child instanceof HTMLElement &&
      !child.matches("button, [role='button'], [role='toolbar']") &&
      extractCleanLines(child).length > 0
  );
  const target = blocks.length > 0 ? blocks[blocks.length - 1] : region;
  if (!target) return null;

  const lines = extractCleanLines(target);
  if (lines.length === 0) return null;
  if (lines.length === 1) {
    return { speaker: "Partner", text: lines[0] ?? "" };
  }
  return {
    speaker: lines[0] ?? "Partner",
    text: lines.slice(1).join(" ").trim(),
  };
}

function flushSettledOpponentCaption(): void {
  if (!pendingSettleCaption) return;
  const { speaker, text } = pendingSettleCaption;
  const key = `${speaker}::${text}`;
  pendingSettleCaption = null;
  if (key === lastCommittedCaptionKey) return;
  lastCommittedCaptionKey = key;

  const finalMsg: ExtensionMsg = {
    type: "CAPTION_UPDATE",
    payload: {
      speaker,
      text,
      isFinal: true,
      ts: Date.now(),
    },
  };
  chrome.runtime.sendMessage(finalMsg).catch(() => {});
}

function emitCaptionCoalesced(): void {
  if (captionTimer !== null) return;
  captionTimer = window.setTimeout(() => {
    captionTimer = null;
    if (captionRafId !== null) {
      window.cancelAnimationFrame(captionRafId);
    }
    captionRafId = window.requestAnimationFrame(() => {
      captionRafId = null;
      if (!captionRegionEl || !captionRegionEl.isConnected) return;
      const parsed = extractLatestCaption(captionRegionEl);
      if (!parsed || !parsed.text) return;

      // Use Google Meet's own self-caption updates as an authoritative VAD speech signal
      if (isSelfSpeakerLabel(parsed.speaker)) {
        const selfKey = `${parsed.speaker}::${parsed.text}`;
        if (selfKey !== lastSelfCaptionKey) {
          lastSelfCaptionKey = selfKey;
          emitMeetSpeechActivity("self_caption");
        }
        return;
      }
      if (isSelfCaption(parsed.speaker)) return;

      const dedupKey = `${parsed.speaker}::${parsed.text}`;
      if (dedupKey === lastEmittedCaptionKey) return;
      lastEmittedCaptionKey = dedupKey;

      // Flush prior speaker's unsettled caption immediately on speaker switch
      if (pendingSettleCaption && pendingSettleCaption.speaker !== parsed.speaker) {
        if (captionSettleTimer !== null) {
          window.clearTimeout(captionSettleTimer);
          captionSettleTimer = null;
        }
        flushSettledOpponentCaption();
      }

      const liveMsg: ExtensionMsg = {
        type: "CAPTION_UPDATE",
        payload: {
          speaker: parsed.speaker,
          text: parsed.text,
          isFinal: false,
          ts: Date.now(),
        },
      };
      chrome.runtime.sendMessage(liveMsg).catch(() => {});

      // Commit final opponent turn after 950ms stability (avoids duplicate multi-sentence turns)
      pendingSettleCaption = parsed;
      if (captionSettleTimer !== null) {
        window.clearTimeout(captionSettleTimer);
      }
      captionSettleTimer = window.setTimeout(() => {
        captionSettleTimer = null;
        flushSettledOpponentCaption();
      }, CAPTION_FINAL_SETTLE_MS);
    });
  }, CAPTION_COALESCE_MS);
}

function emitMeetState(force = false): void {
  const inMeeting = isInActiveMeeting();
  const micMuted = readMicMuted(micButtonEl);
  const ccEnabled = readCcEnabled(ccButtonEl);

  if (ccEnabled && (!captionRegionEl || !captionRegionEl.isConnected)) {
    if (ccActiveSinceTs === null) {
      ccActiveSinceTs = Date.now();
    }
  } else {
    ccActiveSinceTs = null;
  }

  const domDrift =
    ccEnabled &&
    ccActiveSinceTs !== null &&
    Date.now() - ccActiveSinceTs >= DOM_DRIFT_THRESHOLD_MS;

  const sig = `${inMeeting}|${micMuted}|${ccEnabled}|${domDrift}`;
  if (!force && sig === lastStateSignature) return;
  lastStateSignature = sig;

  const msg: ExtensionMsg = {
    type: "MEET_STATE",
    payload: {
      inMeeting,
      micMuted,
      ccEnabled,
      domDrift,
    },
  };
  chrome.runtime.sendMessage(msg).catch(() => {
    /* ignore */
  });
}

function attachScopedObservers(): void {
  // 1. Mic button observer (attributes only, subtree: false)
  if (!micButtonEl || !micButtonEl.isConnected) {
    micObserver?.disconnect();
    micButtonEl = findMicButton();
    if (micButtonEl) {
      micObserver = new MutationObserver(() => emitMeetState());
      micObserver.observe(micButtonEl, {
        attributes: true,
        attributeFilter: ["aria-pressed", "data-is-muted", "aria-label"],
        subtree: false,
      });
    }
  }

  // 2. CC button observer (attributes only, subtree: false)
  if (!ccButtonEl || !ccButtonEl.isConnected) {
    ccObserver?.disconnect();
    ccButtonEl = findCcButton();
    if (ccButtonEl) {
      ccObserver = new MutationObserver(() => {
        attachScopedObservers();
        emitMeetState();
      });
      ccObserver.observe(ccButtonEl, {
        attributes: true,
        attributeFilter: ["aria-pressed", "aria-label"],
        subtree: false,
      });
    }
  }

  // 3. Caption region observer: scan when CC is enabled (or if caption region already exists in DOM)
  const ccEnabled = readCcEnabled(ccButtonEl);
  if (!captionRegionEl || !captionRegionEl.isConnected) {
    captionObserver?.disconnect();
    captionRegionEl = findCaptionRegion();
    if (captionRegionEl) {
      captionObserver = new MutationObserver(() => emitCaptionCoalesced());
      captionObserver.observe(captionRegionEl, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: false,
      });
      emitCaptionCoalesced();
    } else if (!ccEnabled) {
      captionObserver = null;
    }
  }

  // 4. Self-tile audio-wave observer (scoped strictly to Meet's small 3-bar VAD indicator)
  if (!selfIndicatorEl || !selfIndicatorEl.isConnected) {
    selfVadObserver?.disconnect();
    selfIndicatorEl = findSelfSpeakingIndicator();
    if (selfIndicatorEl) {
      selfVadObserver = new MutationObserver(() => {
        if (readMicMuted(micButtonEl)) return;
        // Meet removes/toggles silent classes or animates bar styles when WebRTC VAD detects voice
        const cls = selfIndicatorEl?.className ?? "";
        const speakingAttr = selfIndicatorEl?.getAttribute("data-speaking");
        if (speakingAttr === "false") return;
        if (/\b(?:gjg47c|IisKdb|S7urwe)\b/.test(cls) || speakingAttr === "true") {
          emitMeetSpeechActivity("self_tile");
        }
      });
      selfVadObserver.observe(selfIndicatorEl, {
        attributes: true,
        attributeFilter: ["class", "style", "data-speaking"],
        subtree: true,
      });
    }
  }

  emitMeetState();
}

function isEditableElement(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return true;
  if (target.isContentEditable) return true;
  return Boolean(target.closest("[contenteditable='true'], [role='textbox']"));
}

// Capture-phase 1/2/3 key relay (FR-11): protects Meet chat & never binds Space/Esc
window.addEventListener(
  "keydown",
  (event: KeyboardEvent) => {
    if (!branchesVisible) return;
    if (event.ctrlKey || event.altKey || event.metaKey || event.shiftKey) return;
    if (event.key !== "1" && event.key !== "2" && event.key !== "3") return;
    if (isEditableElement(event.target) || isEditableElement(document.activeElement)) return;

    event.preventDefault();
    event.stopPropagation();
    const branchIndex = Number(event.key) as 1 | 2 | 3;
    const msg: ExtensionMsg = {
      type: "KEY_RELAY",
      payload: { branchIndex, source: "meet_keydown" },
    };
    chrome.runtime.sendMessage(msg).catch(() => {
      /* ignore */
    });
  },
  { capture: true }
);

chrome.runtime.onMessage.addListener((rawMsg: ExtensionMsg) => {
  if (rawMsg.type === "BRANCHES_VISIBLE") {
    branchesVisible = rawMsg.payload.visible;
  } else if (rawMsg.type === "VAD_SPEECH_START") {
    vadSpeechActive = true;
  } else if (rawMsg.type === "VAD_SPEECH_END") {
    vadSpeechActive = false;
    lastVadSpeechEndTs = rawMsg.payload.ts;
  } else if (rawMsg.type === "QUERY_MEET_STATE") {
    attachScopedObservers();
    emitMeetState(true);
  }
});

// Lightweight discovery heartbeat (1.5s) to re-attach scoped nodes if Meet re-renders controls
attachScopedObservers();
window.setInterval(attachScopedObservers, 1500);
