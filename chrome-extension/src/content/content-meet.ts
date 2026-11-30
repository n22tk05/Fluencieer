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
const CAPTION_COALESCE_MS = 20;
const CAPTION_FINAL_SETTLE_MS = 550;
const DOM_DRIFT_THRESHOLD_MS = 5000;

const SKIP_TEXT_ANCESTOR_SELECTOR =
  "button, [role='button'], [role='menu'], [role='toolbar'], [role='tooltip'], [aria-hidden='true'], i, svg, style, script, .google-material-icons, .material-icons, .material-symbols-outlined";
const SPEAKER_NAME_SELECTOR = ".NWpY1d, .zs7s8d, .KcIKyf, [data-self-name]";
const CAPTION_TEXT_SELECTOR = ".ygicle, .VbkSUe, .iTTPOb, .BH1RWd";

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

function isVisibleContainer(el: HTMLElement): boolean {
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
}

function findCaptionRegion(): HTMLElement | null {
  // 1. ARIA-first: visible role="region" with Captions / Phụ đề label
  const regions = Array.from(document.querySelectorAll<HTMLElement>("[role='region'][aria-label]")).filter(
    (el) => CC_LABEL_RE.test(el.getAttribute("aria-label") ?? "")
  );
  const visibleRegion = regions.find(isVisibleContainer);
  if (visibleRegion) return visibleRegion;
  if (regions[0]) return regions[0];

  // 2. Non-button container carrying Captions / Phụ đề aria-label
  const labeled = Array.from(document.querySelectorAll<HTMLElement>("div[aria-label], section[aria-label]")).filter(
    (el) => {
      const label = (el.getAttribute("aria-label") ?? "").trim();
      return /^(captions|subtitles|phụ đề)\b/i.test(label) && !EXCLUDE_MENU_RE.test(label);
    }
  );
  const visibleLabeled = labeled.find(isVisibleContainer);
  if (visibleLabeled) return visibleLabeled;
  if (labeled[0]) return labeled[0];

  // 3. Known Google Meet caption container fallbacks (safe because only queried when CC is ON)
  const fallbacks = Array.from(
    document.querySelectorAll<HTMLElement>("[jsname='DSzRmc'], [jsname='tgaKEf'], .a4cQT, .iOzk7")
  );
  return fallbacks.find(isVisibleContainer) ?? fallbacks[0] ?? null;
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

function extractCleanText(el: HTMLElement, excludeEl?: HTMLElement | null): string {
  // Clone-free text walk skipping buttons, tooltips, aria-hidden nodes & Material icon ligatures
  const chunks: string[] = [];
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  let node = walker.nextNode();
  while (node) {
    const parent = node.parentElement;
    if (
      parent &&
      (!excludeEl || !excludeEl.contains(parent)) &&
      !parent.closest(SKIP_TEXT_ANCESTOR_SELECTOR)
    ) {
      const text = (node.textContent ?? "").replace(/\s+/g, " ").trim();
      if (text) {
        chunks.push(text);
      }
    }
    node = walker.nextNode();
  }
  return chunks.join(" ").replace(/\s+/g, " ").trim();
}

function parseTurnBlock(block: HTMLElement): { speaker: string; text: string } | null {
  // 1. Structural speaker-name + caption-body extraction (never steals 1st sentence chunk as speaker!)
  const speakerEl = block.querySelector<HTMLElement>(SPEAKER_NAME_SELECTOR);
  const bodyEl = block.querySelector<HTMLElement>(CAPTION_TEXT_SELECTOR);

  if (speakerEl && bodyEl) {
    const speaker = extractCleanText(speakerEl) || (speakerEl.getAttribute("data-self-name") ?? "").trim();
    const text = extractCleanText(bodyEl);
    if (text) {
      return { speaker: speaker || "Partner", text };
    }
  }

  if (speakerEl) {
    const speaker = extractCleanText(speakerEl) || (speakerEl.getAttribute("data-self-name") ?? "").trim();
    const speakerHeader = speakerEl.parentElement && speakerEl.parentElement !== block ? speakerEl.parentElement : speakerEl;
    const text = extractCleanText(block, speakerHeader);
    if (text) {
      return { speaker: speaker || "Partner", text };
    }
    return null;
  }

  // 2. Avatar-anchored header/body split (immune to Meet CSS class renames)
  const avatar = block.querySelector<HTMLElement>("img");
  if (avatar) {
    const children = Array.from(block.children).filter(
      (c): c is HTMLElement => c instanceof HTMLElement && !c.matches(SKIP_TEXT_ANCESTOR_SELECTOR)
    );
    if (children.length >= 2) {
      const headerEl = children.find((c) => c.contains(avatar)) ?? children[0];
      const bodyParts = children.filter((c) => c !== headerEl);
      const speaker = headerEl ? extractCleanText(headerEl) : "";
      const text = bodyParts
        .map((el) => extractCleanText(el))
        .filter(Boolean)
        .join(" ")
        .trim();
      if (text) {
        return { speaker: speaker || "Partner", text };
      }
    }
  }

  // 3. Single-body fallback (keep whole sentence intact; never split caption spans into speaker+text)
  const text = extractCleanText(block);
  if (!text) return null;
  return { speaker: "Partner", text };
}

function findTurnBlocks(region: HTMLElement): HTMLElement[] {
  // Strategy 1: Known Google Meet per-speaker turn wrappers (deduplicated so child never masks parent)
  const rawKnown = Array.from(region.querySelectorAll<HTMLElement>(".nMcdL, .TBMuR")).filter(
    (el) => !el.closest(SKIP_TEXT_ANCESTOR_SELECTOR)
  );
  if (rawKnown.length > 0) {
    return rawKnown.filter((el) => !rawKnown.some((other) => other !== el && other.contains(el)));
  }

  // Strategy 2: Avatar-anchored structural discovery (immune to Google Meet CSS class obfuscation)
  const avatars = Array.from(region.querySelectorAll<HTMLImageElement>("img")).filter(
    (img) => !img.closest(SKIP_TEXT_ANCESTOR_SELECTOR)
  );
  if (avatars.length > 0) {
    const discovered: HTMLElement[] = [];
    for (const img of avatars) {
      let cur: HTMLElement | null = img.parentElement;
      let best: HTMLElement | null = null;
      for (let depth = 0; depth < 4 && cur && cur !== region; depth++) {
        const imgsInside = cur.querySelectorAll("img").length;
        if (imgsInside > 1) break;
        if (cur.children.length >= 2 && extractCleanText(cur).length > 0) {
          best = cur;
        }
        cur = cur.parentElement;
      }
      if (best && !discovered.includes(best)) {
        discovered.push(best);
      }
    }
    if (discovered.length > 0) {
      return discovered;
    }
  }

  // Strategy 3: Descend through single-child wrapper divs to reach the list of turn blocks
  let container: HTMLElement = region;
  for (let depth = 0; depth < 4; depth++) {
    const kids = Array.from(container.children).filter(
      (c): c is HTMLElement =>
        c instanceof HTMLElement &&
        !c.matches(SKIP_TEXT_ANCESTOR_SELECTOR) &&
        extractCleanText(c).length > 0
    );
    if (kids.length === 1 && kids[0]) {
      container = kids[0];
    } else if (kids.length > 1) {
      return kids;
    } else {
      break;
    }
  }
  return [container];
}

function extractCaptionTurns(region: HTMLElement): Array<{ speaker: string; text: string }> {
  const blocks = findTurnBlocks(region);
  const turns: Array<{ speaker: string; text: string }> = [];
  for (const block of blocks) {
    const parsed = parseTurnBlock(block);
    if (parsed && parsed.text) {
      turns.push(parsed);
    }
  }
  return turns;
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
      const turns = extractCaptionTurns(captionRegionEl);
      if (turns.length === 0) return;

      // 1. Check latest self-caption turn for Google Meet VAD speech activity
      for (let i = turns.length - 1; i >= 0; i--) {
        const turn = turns[i];
        if (turn && isSelfSpeakerLabel(turn.speaker)) {
          const selfKey = `${turn.speaker}::${turn.text}`;
          if (selfKey !== lastSelfCaptionKey) {
            lastSelfCaptionKey = selfKey;
            emitMeetSpeechActivity("self_caption");
          }
          break;
        }
      }

      // 2. Walk bottom-up to pick the latest OPPONENT turn (never masked by a self-caption below it!)
      let parsed: { speaker: string; text: string } | null = null;
      for (let i = turns.length - 1; i >= 0; i--) {
        const turn = turns[i];
        if (turn && !isSelfCaption(turn.speaker)) {
          parsed = turn;
          break;
        }
      }
      if (!parsed || !parsed.text) return;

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

  // 3. Caption region observer: ALWAYS verify we are attached to the latest VISIBLE caption region
  // (fixes stale/hidden container lock after Meet refresh, leave/rejoin, or CC toggle!)
  const ccEnabled = readCcEnabled(ccButtonEl);
  const discoveredRegion = findCaptionRegion();
  const needsReattach =
    !captionRegionEl ||
    !captionRegionEl.isConnected ||
    (discoveredRegion !== null &&
      discoveredRegion !== captionRegionEl &&
      (isVisibleContainer(discoveredRegion) || !isVisibleContainer(captionRegionEl)));

  if (needsReattach) {
    captionObserver?.disconnect();
    captionObserver = null;
    captionRegionEl = discoveredRegion;
    if (captionRegionEl) {
      captionObserver = new MutationObserver(() => emitCaptionCoalesced());
      captionObserver.observe(captionRegionEl, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: false,
      });
      emitCaptionCoalesced();
    }
  } else if (ccEnabled && captionRegionEl) {
    // Lightweight self-healing poll (1.5s, deduplicated by lastEmittedCaptionKey)
    emitCaptionCoalesced();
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
