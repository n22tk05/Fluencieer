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
  gloss: HTMLSpanElement;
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
  private readonly bannerDomDrift = mustGet<HTMLDivElement>("banner-dom-drift");

  // Setup gates
  private readonly gateMeet = mustGet<HTMLDivElement>("gate-meet");
  private readonly gateCc = mustGet<HTMLDivElement>("gate-cc");
  private readonly gateMic = mustGet<HTMLDivElement>("gate-mic");
  private readonly gateServer = mustGet<HTMLDivElement>("gate-server");
  private readonly btnStartLive = mustGet<HTMLButtonElement>("btn-start-live");
  private readonly pairStatus = mustGet<HTMLDivElement>("pair-status");
  private readonly vocabChips = mustGet<HTMLDivElement>("vocab-chips");

  // Live view
  private readonly btnToggleVi = mustGet<HTMLButtonElement>("btn-toggle-vi");
  private readonly cardOpponent = mustGet<HTMLElement>("card-opponent");
  private readonly opponentSpeaker = mustGet<HTMLSpanElement>("opponent-speaker");
  private readonly opponentEn = mustGet<HTMLParagraphElement>("opponent-en");
  private readonly opponentVi = mustGet<HTMLParagraphElement>("opponent-vi");

  private readonly cardListening = mustGet<HTMLElement>("card-listening");
  private readonly cardTeleprompter = mustGet<HTMLElement>("card-teleprompter");
  private readonly scriptPrefix = mustGet<HTMLSpanElement>("script-prefix");
  private readonly scriptLocked = mustGet<HTMLSpanElement>("script-locked");
  private readonly branchRail = mustGet<HTMLDivElement>("branch-rail");
  private readonly branchFooterHint = mustGet<HTMLDivElement>("branch-footer-hint");

  private readonly branchRows: readonly [BranchRowEls, BranchRowEls, BranchRowEls] = [
    {
      row: mustGet<HTMLButtonElement>("branch-row-1"),
      en: mustGet<HTMLSpanElement>("branch-en-1"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-1"),
    },
    {
      row: mustGet<HTMLButtonElement>("branch-row-2"),
      en: mustGet<HTMLSpanElement>("branch-en-2"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-2"),
    },
    {
      row: mustGet<HTMLButtonElement>("branch-row-3"),
      en: mustGet<HTMLSpanElement>("branch-en-3"),
      gloss: mustGet<HTMLSpanElement>("branch-gloss-3"),
    },
  ];

  private lastVocabSignature = "";

  render(state: Readonly<SidePanelState>, onRemoveVocab?: (term: string) => void): void {
    // 1. View switch
    this.shell.dataset["view"] = state.view;
    this.viewSetup.classList.toggle("hidden", state.view !== "setup");
    this.viewLive.classList.toggle("hidden", state.view !== "live");

    // 2. Header: multi-tab rebind + sticky Mic pill
    this.btnRebind.classList.toggle("hidden", state.meetTabCount <= 1);
    const micLive = state.micGranted && !state.micMuted && state.inMeeting;
    this.btnMicPill.dataset["state"] = micLive ? "live" : "off";
    this.micPillLabel.textContent = micLive ? "Đang nghe" : "Mic tắt";

    // 3. Banners (Degraded Mode for WS / Sidecar / Gemini STT + DOM Drift)
    const isDegraded = state.wsStatus === "degraded" || state.sttDegraded;
    this.bannerDegraded.classList.toggle("hidden", !isDegraded);
    if (isDegraded) {
      this.bannerDegradedText.textContent =
        state.wsStatus === "degraded" ? state.wsStatusMessage : state.sttDegradedMessage;
    }
    this.bannerDomDrift.classList.toggle("hidden", !state.domDrift);

    // 4. Setup gates (FR-1: require Meet + CC + Mic + Local Server before entering Live)
    this.gateMeet.dataset["ok"] = String(state.inMeeting);
    this.gateCc.dataset["ok"] = String(state.ccEnabled);
    this.gateMic.dataset["ok"] = String(state.micGranted);
    this.gateServer.dataset["ok"] = String(state.wsStatus === "connected");
    const allGatesReady =
      state.inMeeting && state.ccEnabled && state.micGranted && state.wsStatus === "connected";
    this.btnStartLive.disabled = !allGatesReady;
    this.pairStatus.textContent = state.wsStatusMessage;
    this.pairStatus.dataset["status"] = state.wsStatus;

    this.renderVocabChips(state.vocabTerms, onRemoveVocab);

    // 5. Live view: Opponent card (collapses to 1-line EN during Speaking Pause)
    this.btnToggleVi.textContent = state.showViTranslation ? "Dịch VI: Bật" : "Dịch VI: Tắt";
    this.btnToggleVi.setAttribute("aria-pressed", String(state.showViTranslation));

    const isPauseOrLocked = state.livePhase !== "listening";
    this.cardOpponent.dataset["collapsed"] = String(isPauseOrLocked);
    this.opponentSpeaker.textContent = state.opponentSpeaker;
    this.opponentEn.textContent = state.opponentEn;

    const showVi = !isPauseOrLocked && state.showViTranslation && state.opponentVi.length > 0;
    this.opponentVi.classList.toggle("hidden", !showVi);
    if (showVi) {
      this.opponentVi.textContent = state.opponentVi;
    }

    // 6. Live view: Listening calm card vs Teleprompter card
    this.cardListening.classList.toggle("hidden", isPauseOrLocked);
    this.cardTeleprompter.classList.toggle("hidden", !isPauseOrLocked);

    if (!isPauseOrLocked) {
      return;
    }

    // Script prefix + locked highlight (auto-scroll to newest trailing lines)
    // Belt-and-suspenders dedup: never render lockedText twice if scriptPrefix already ends with it
    let displayPrefix = state.scriptPrefix.trim();
    const displayLocked = state.lockedText.trim();
    if (
      displayPrefix.length > 0 &&
      displayLocked.length > 0 &&
      displayPrefix.toLowerCase().endsWith(displayLocked.toLowerCase())
    ) {
      displayPrefix = displayPrefix.slice(0, displayPrefix.length - displayLocked.length).trimEnd();
    }

    const hasPrefix = displayPrefix.length > 0;
    const hasLocked = displayLocked.length > 0;
    this.scriptPrefix.textContent =
      hasPrefix || hasLocked ? displayPrefix : "Đang nghe giọng nói...";
    this.scriptLocked.classList.toggle("hidden", !hasLocked);
    if (hasLocked) {
      this.scriptLocked.textContent = hasPrefix ? ` ${displayLocked}` : displayLocked;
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

      // In branch_locked state, hide unselected rows and emphasize locked row
      if (state.livePhase === "branch_locked" && state.lockedBranchId !== branch.id) {
        rowEls.row.classList.add("hidden");
        continue;
      }

      rowEls.row.classList.remove("hidden");
      rowEls.row.dataset["locked"] = String(state.lockedBranchId === branch.id);
      rowEls.en.textContent = branch.en;
      const hasGloss = branch.gloss.trim().length > 0;
      rowEls.gloss.classList.toggle("hidden", !hasGloss);
      rowEls.gloss.textContent = hasGloss ? branch.gloss : "";
    }

    // Calm Fact-Locked hint for 1-2 authoritative branches (docs/design-guidelines.md §3.4)
    const isFactLocked =
      state.livePhase === "speaking_pause_fact_locked" &&
      state.branches.length >= 1 &&
      state.branches.length <= 2;
    this.branchFooterHint.classList.toggle("hidden", !isFactLocked);
    if (isFactLocked) {
      this.branchFooterHint.textContent = `${state.branches.length} đáp án xác thực từ ngữ cảnh`;
    }
  }

  private renderVocabChips(terms: readonly string[], onRemove?: (term: string) => void): void {
    const sig = terms.join("\u001f");
    if (sig === this.lastVocabSignature) return;
    this.lastVocabSignature = sig;

    this.vocabChips.replaceChildren();
    for (const term of terms.slice(0, 80)) {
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
