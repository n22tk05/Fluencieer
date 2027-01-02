/**
 * Surgical DOM Renderer (renderer.ts).
 *
 * Strict invariants:
 * - Caches all DOM references once at construction
 * - Updates text strictly via `textContent` (ZERO `innerHTML` anywhere — XSS-safe on live Meet CC)
 * - Keeps Live View <= 560px height by collapsing Opponent Card to 1-line EN during Speaking Pause
 */

import type { SidePanelState } from "./state-store";

interface BranchRowEls {
  row: HTMLButtonElement;
  en: HTMLSpanElement;
  tagBadge: HTMLSpanElement;
  endBadge: HTMLSpanElement;
  subVi: HTMLSpanElement;
  gloss: HTMLSpanElement;
}

interface NextBranchRowEls {
  row: HTMLButtonElement;
  en: HTMLSpanElement;
  tagBadge: HTMLSpanElement;
  subVi: HTMLSpanElement;
}

function mustGet<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required Side Panel element #${id}`);
  }
  return el as T;
}

export class SidePanelRenderer {
  private readonly shell = mustGet<HTMLDivElement>("app");
  private readonly viewSetup = mustGet<HTMLElement>("view-setup");
  private readonly viewLive = mustGet<HTMLElement>("view-live");

  // Header
  private readonly btnRebind = mustGet<HTMLButtonElement>("btn-rebind");
  private readonly btnMicPill = mustGet<HTMLButtonElement>("btn-mic-pill");
  private readonly micPillLabel = mustGet<HTMLSpanElement>("mic-pill-label");

  // Banners
  private readonly bannerDegraded = mustGet<HTMLDivElement>("banner-degraded");
  private readonly bannerDegradedText = mustGet<HTMLSpanElement>("banner-degraded-text");

  // Setup gates
  private readonly gateMeet = mustGet<HTMLDivElement>("gate-meet");
  private readonly gateMic = mustGet<HTMLDivElement>("gate-mic");
  private readonly gateServer = mustGet<HTMLDivElement>("gate-server");
  private readonly btnStartLive = mustGet<HTMLButtonElement>("btn-start-live");
  private readonly vocabChips = mustGet<HTMLDivElement>("vocab-chips");

  // Live view
  private readonly btnToggleLoopback = mustGet<HTMLButtonElement>("btn-toggle-loopback");
  private readonly btnToggleVi = mustGet<HTMLButtonElement>("btn-toggle-vi");
  private readonly cardOpponent = mustGet<HTMLElement>("card-opponent");
  private readonly conversationHistory = mustGet<HTMLDivElement>("conversation-history");
  private readonly opponentSpeaker = mustGet<HTMLSpanElement>("opponent-speaker");
  private readonly opponentEn = mustGet<HTMLParagraphElement>("opponent-en");
  private readonly opponentVi = mustGet<HTMLParagraphElement>("opponent-vi");
  private readonly opponentHints = mustGet<HTMLDivElement>("opponent-hints");

  private readonly cardListening = mustGet<HTMLElement>("card-listening");
  private readonly cardTeleprompter = mustGet<HTMLElement>("card-teleprompter");
  private readonly scriptPrefix = mustGet<HTMLSpanElement>("script-prefix");
  private readonly lockedCueBox = mustGet<HTMLDivElement>("locked-cue-box");
  private readonly scriptLocked = mustGet<HTMLSpanElement>("script-locked");
  private readonly branchRail = mustGet<HTMLDivElement>("branch-rail");
  private readonly nextPreviewBox = mustGet<HTMLDivElement>("next-preview-box");
  private readonly branchFooterHint = mustGet<HTMLDivElement>("branch-footer-hint");

  private readonly branchRows: readonly [BranchRowEls, BranchRowEls, BranchRowEls] = [
    {
      row: mustGet<HTMLButtonElement>("branch-row-1"),
      en: mustGet<HTMLSpanElement>("branch-en-1"),
      tagBadge: mustGet<HTMLSpanElement>("branch-tag-1"),
      endBadge: mustGet<HTMLSpanElement>("branch-end-1"),
      subVi: mustGet<HTMLSpanElement>("branch-sub-1"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-1"),
    },
    {
      row: mustGet<HTMLButtonElement>("branch-row-2"),
      en: mustGet<HTMLSpanElement>("branch-en-2"),
      tagBadge: mustGet<HTMLSpanElement>("branch-tag-2"),
      endBadge: mustGet<HTMLSpanElement>("branch-end-2"),
      subVi: mustGet<HTMLSpanElement>("branch-sub-2"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-2"),
    },
    {
      row: mustGet<HTMLButtonElement>("branch-row-3"),
      en: mustGet<HTMLSpanElement>("branch-en-3"),
      tagBadge: mustGet<HTMLSpanElement>("branch-tag-3"),
      endBadge: mustGet<HTMLSpanElement>("branch-end-3"),
      subVi: mustGet<HTMLSpanElement>("branch-sub-3"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-3"),
    },
  ];

  private readonly nextBranchRows: readonly [
    NextBranchRowEls,
    NextBranchRowEls,
    NextBranchRowEls,
  ] = [
    {
      row: mustGet<HTMLButtonElement>("next-branch-row-1"),
      en: mustGet<HTMLSpanElement>("next-branch-en-1"),
      tagBadge: mustGet<HTMLSpanElement>("next-branch-tag-1"),
      subVi: mustGet<HTMLSpanElement>("next-branch-sub-1"),
    },
    {
      row: mustGet<HTMLButtonElement>("next-branch-row-2"),
      en: mustGet<HTMLSpanElement>("next-branch-en-2"),
      tagBadge: mustGet<HTMLSpanElement>("next-branch-tag-2"),
      subVi: mustGet<HTMLSpanElement>("next-branch-sub-2"),
    },
    {
      row: mustGet<HTMLButtonElement>("next-branch-row-3"),
      en: mustGet<HTMLSpanElement>("next-branch-en-3"),
      tagBadge: mustGet<HTMLSpanElement>("next-branch-tag-3"),
      subVi: mustGet<HTMLSpanElement>("next-branch-sub-3"),
    },
  ];

  private lastVocabSignature = "";
  private lastHistorySignature = "";
  private lastHintsSignature = "";

  render(state: Readonly<SidePanelState>, onRemoveVocab?: (term: string) => void): void {
    // 1. View switch
    this.shell.dataset["view"] = state.view;
    this.viewSetup.classList.toggle("hidden", state.view !== "setup");
    this.viewLive.classList.toggle("hidden", state.view !== "live");

    // 2. Header: multi-tab rebind + sticky Mic pill
    this.btnRebind.classList.toggle("hidden", state.meetTabCount <= 1);
    const micLive = state.micGranted && !state.micMuted;
    this.btnMicPill.dataset["state"] = micLive ? "live" : "off";
    this.btnMicPill.setAttribute("aria-pressed", String(micLive));
    this.btnMicPill.title = !state.micGranted
      ? "Cấp quyền Mic"
      : micLive
        ? "Nhấn để tắt Mic"
        : "Nhấn để bật Mic";
    this.micPillLabel.textContent = micLive ? "Mic bật" : "Mic tắt";

    // 3. Banners (Degraded Mode for WS / Sidecar / Gemini STT)
    const isDegraded = state.wsStatus === "degraded" || state.sttDegraded;
    this.bannerDegraded.classList.toggle("hidden", !isDegraded);
    if (isDegraded) {
      this.bannerDegradedText.textContent =
        state.wsStatus === "degraded" ? state.wsStatusMessage : state.sttDegradedMessage;
    }

    // 4. Setup gates (Meet + Mic + Local Server required; opponent STT runs via Local Whisper tabCapture)
    this.gateMeet.dataset["ok"] = String(state.inMeeting);
    this.gateMic.dataset["ok"] = String(state.micGranted);
    this.gateServer.dataset["ok"] = String(state.wsStatus === "connected");
    const allGatesReady =
      state.inMeeting && state.micGranted && state.wsStatus === "connected";
    this.btnStartLive.disabled = !allGatesReady;

    this.renderVocabChips(state.vocabTerms, onRemoveVocab);

    // 5. Live view: Opponent card (collapses to 1-line EN during Speaking Pause)
    this.btnToggleLoopback.textContent = state.loopbackEnabled ? "Nghe: Bật" : "Nghe: Tắt";
    this.btnToggleLoopback.setAttribute("aria-pressed", String(state.loopbackEnabled));
    this.btnToggleVi.textContent = state.showViTranslation ? "Dịch VI: Bật" : "Dịch VI: Tắt";
    this.btnToggleVi.setAttribute("aria-pressed", String(state.showViTranslation));

    const isPauseOrLocked = state.livePhase !== "listening";
    // Keep Opponent EN + VI card expanded when proactive starter branches appear before user starts speaking!
    const collapseOpponent = isPauseOrLocked && !state.proactiveReady;
    this.cardOpponent.dataset["collapsed"] = String(collapseOpponent);
    this.renderConversationHistory(state.conversationHistory);
    this.opponentSpeaker.textContent = state.opponentSpeaker;
    this.opponentEn.textContent = state.opponentEn;

    const showVi = !collapseOpponent && state.showViTranslation && state.opponentVi.length > 0;
    this.opponentVi.classList.toggle("hidden", !showVi);
    if (showVi) {
      this.opponentVi.textContent = state.opponentVi;
    }

    this.renderOpponentHints(state.opponentHints, collapseOpponent);

    // 6. Live view: Listening calm card vs Teleprompter card
    this.cardListening.classList.toggle("hidden", isPauseOrLocked);
    this.cardTeleprompter.classList.toggle("hidden", !isPauseOrLocked);

    if (!isPauseOrLocked) {
      return;
    }

    // Live spoken script on top (fixed 2-line height prevents vertical jump)
    const displayPrefix = state.scriptPrefix.trim();
    const displayLocked = state.lockedText.trim();
    const hasPrefix = displayPrefix.length > 0;
    // Always pin the locked branch cleanly right underneath the reader's script (#locked-cue-box)
    // so newly generated follow-up branches can stream/render directly below it in #branch-rail!
    const showLockedBox = displayLocked.length > 0;
    this.scriptPrefix.textContent = hasPrefix
      ? displayPrefix
      : state.proactiveReady
        ? "Gợi ý mở lời cho câu hỏi trên:"
        : "Đang nghe giọng nói...";
    this.lockedCueBox.classList.toggle("hidden", !showLockedBox);
    if (showLockedBox) {
      this.renderBranchTextWithProgress(
        this.scriptLocked,
        displayLocked,
        state.lockedConsumedWords
      );
    }
    const scriptBox = this.scriptPrefix.parentElement;
    if (scriptBox) {
      scriptBox.scrollTop = scriptBox.scrollHeight;
    }

    this.branchRail.dataset["dimmed"] = String(state.branchesDimmed);

    // Surgical update of 1-3 cached branch rows
    for (let i = 0; i < 3; i++) {
      const rowEls = this.branchRows[i];
      if (!rowEls) continue;
      const branch = state.branches[i];

      if (!branch) {
        rowEls.row.classList.add("hidden");
        continue;
      }

      rowEls.row.classList.remove("hidden");
      // When locked branch is pinned in #locked-cue-box, #branch-rail holds the NEW follow-up branches
      // so none of them should be dimmed or marked as the old locked row!
      rowEls.row.dataset["locked"] = "false";
      rowEls.row.dataset["dimmed"] = "false";
      const isEnding = Boolean(branch.is_ending);
      rowEls.row.dataset["ending"] = String(isEnding);
      const intentTag = (branch.intent_label ?? "").trim();
      rowEls.tagBadge.classList.toggle("hidden", intentTag.length === 0);
      rowEls.tagBadge.textContent = intentTag;
      rowEls.tagBadge.title = (branch.source_snippet ?? "").trim();
      rowEls.endBadge.classList.toggle("hidden", !isEnding);
      this.renderBranchTextWithProgress(rowEls.en, branch.en, 0);
      const subViText = state.showViTranslation ? (branch.sub_vi ?? "").trim() : "";
      rowEls.subVi.classList.toggle("hidden", subViText.length === 0);
      rowEls.subVi.textContent = subViText;
      const glossText = branch.gloss.trim();
      const hasGloss =
        state.showViTranslation &&
        subViText.length === 0 &&
        glossText.length > 0 &&
        glossText !== "...";
      rowEls.gloss.classList.toggle("hidden", !hasGloss);
      rowEls.gloss.textContent = hasGloss ? glossText : "";
    }

    // Look-ahead preview panel: appears below the locked branch so user can glance at the next 3 options
    const showNextPreview =
      state.livePhase === "branch_locked" && state.nextBranches.length > 0;
    this.nextPreviewBox.classList.toggle("hidden", !showNextPreview);
    if (showNextPreview) {
      for (let i = 0; i < 3; i++) {
        const nextEls = this.nextBranchRows[i];
        if (!nextEls) continue;
        const nb = state.nextBranches[i];
        if (!nb) {
          nextEls.row.classList.add("hidden");
          continue;
        }
        nextEls.row.classList.remove("hidden");
        nextEls.en.textContent = nb.en;
        const tag = (nb.intent_label ?? "").trim();
        nextEls.tagBadge.classList.toggle("hidden", tag.length === 0);
        nextEls.tagBadge.textContent = tag;
        const nbGloss = nb.gloss.trim();
        const nbSub = state.showViTranslation
          ? (nb.sub_vi ?? "").trim() || (nbGloss !== "..." ? nbGloss : "")
          : "";
        nextEls.subVi.classList.toggle("hidden", nbSub.length === 0);
        nextEls.subVi.textContent = nbSub;
      }
    }

    // Calm Turn-Complete badge or Fact-Locked hint
    if (state.turnComplete && state.branches.length === 0) {
      this.branchFooterHint.classList.remove("hidden");
      this.branchFooterHint.dataset["kind"] = "complete";
      this.branchFooterHint.textContent = "✓ Đủ ý — có thể kết thúc câu";
      return;
    }
    const isFactLocked =
      state.livePhase === "speaking_pause_fact_locked" &&
      state.branches.length >= 1 &&
      state.branches.length <= 2;
    this.branchFooterHint.classList.toggle("hidden", !isFactLocked);
    if (isFactLocked) {
      this.branchFooterHint.dataset["kind"] = "fact";
      this.branchFooterHint.textContent = `${state.branches.length} đáp án xác thực từ ngữ cảnh`;
    }
  }

  private renderBranchTextWithProgress(
    el: HTMLSpanElement,
    fullText: string,
    consumedWords: number
  ): void {
    const trimmed = fullText.trim();
    if (consumedWords <= 0 || !trimmed) {
      el.textContent = trimmed;
      return;
    }
    const words = trimmed.split(/\s+/);
    const splitAt = Math.min(words.length, consumedWords);
    const spokenPart = words.slice(0, splitAt).join(" ");
    const remainingPart = words.slice(splitAt).join(" ");

    const spokenSpan = document.createElement("span");
    spokenSpan.className = "branch-spoken";
    spokenSpan.textContent = remainingPart ? `${spokenPart} ` : spokenPart;

    if (!remainingPart) {
      el.replaceChildren(spokenSpan);
      return;
    }

    const remSpan = document.createElement("span");
    remSpan.className = "branch-remaining";
    remSpan.textContent = remainingPart;
    el.replaceChildren(spokenSpan, remSpan);
  }

  private renderConversationHistory(entries: SidePanelState["conversationHistory"]): void {
    const hasEntries = entries.length > 0;
    this.conversationHistory.classList.toggle("hidden", !hasEntries);
    if (!hasEntries) {
      if (this.lastHistorySignature !== "") {
        this.lastHistorySignature = "";
        this.conversationHistory.replaceChildren();
      }
      return;
    }

    const sig = `${entries.length}|${entries[entries.length - 1]?.ts ?? 0}|${entries[entries.length - 1]?.text ?? ""}`;
    if (sig === this.lastHistorySignature) return;
    this.lastHistorySignature = sig;

    const nearBottom =
      this.conversationHistory.scrollHeight -
        this.conversationHistory.scrollTop -
        this.conversationHistory.clientHeight <=
      24;

    this.conversationHistory.replaceChildren();
    for (const item of entries) {
      const row = document.createElement("div");
      row.className = "history-item";
      row.dataset["role"] = item.role;

      const sp = document.createElement("span");
      sp.className = "history-speaker";
      sp.textContent = `${item.speaker}:`;

      const txt = document.createElement("span");
      txt.className = "history-text";
      txt.textContent = item.text;

      row.append(sp, txt);
      this.conversationHistory.appendChild(row);
    }

    if (nearBottom) {
      this.conversationHistory.scrollTop = this.conversationHistory.scrollHeight;
    }
  }

  private renderOpponentHints(
    hints: SidePanelState["opponentHints"],
    collapsed: boolean
  ): void {
    const visible = !collapsed && hints.length > 0;
    this.opponentHints.classList.toggle("hidden", !visible);
    if (!visible) return;

    const sig = hints.map((h) => h.label).join("\u001f");
    if (sig === this.lastHintsSignature) return;
    this.lastHintsSignature = sig;

    this.opponentHints.replaceChildren();
    for (const h of hints.slice(0, 2)) {
      const tag = document.createElement("span");
      tag.className = "opponent-hint-tag";
      tag.textContent = `(${h.label})`;
      if (h.snippet) {
        tag.title = h.snippet;
      }
      this.opponentHints.appendChild(tag);
    }
  }

  private renderVocabChips(terms: readonly string[], onRemove?: (term: string) => void): void {
    const visibleTerms = terms.slice(0, 12);
    this.vocabChips.classList.toggle("hidden", visibleTerms.length === 0);
    const sig = visibleTerms.join("\u001f");
    if (sig === this.lastVocabSignature) return;
    this.lastVocabSignature = sig;

    this.vocabChips.replaceChildren();
    for (const term of visibleTerms) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "vocab-chip";
      chip.textContent = `${term} ×`;
      chip.title = `Xóa từ "${term}"`;
      chip.addEventListener("click", () => onRemove?.(term));
      this.vocabChips.appendChild(chip);
    }
  }
}
