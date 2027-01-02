/**
 * Pre-Meeting Setup controls: notes upload/apply & GitHub Issue/PR context fetcher UI.
 */

import type { WsServerMsg } from "../shared/protocol";
import type { StateStore } from "./state-store";
import type { LocalWsClient } from "./ws-client";

type GithubFetchedPayload = Extract<WsServerMsg, { type: "github.fetched" }>["payload"];

const MAX_TOPIC_LABEL_LEN = 48;

function truncateLabel(raw: string): string {
  const cleaned = raw.replace(/\s+/g, " ").trim();
  if (cleaned.length <= MAX_TOPIC_LABEL_LEN) return cleaned;
  return `${cleaned.slice(0, MAX_TOPIC_LABEL_LEN - 1).trimEnd()}…`;
}

function extractTopicLabel(notes: string, preferred?: string | null): string {
  if (preferred && preferred.trim()) {
    return truncateLabel(preferred);
  }
  const lines = notes.split(/\r?\n/);
  for (const line of lines) {
    const stripped = line
      .replace(/^[\s#>*\-•]+/, "")
      .replace(/[*_`]+/g, "")
      .trim();
    if (stripped.length >= 2) {
      return truncateLabel(stripped);
    }
  }
  return "Ngữ cảnh cuộc họp";
}

export class PrepControls {
  private readonly inputNotesFile = document.getElementById("input-notes-file") as HTMLInputElement;
  private readonly inputNotesText = document.getElementById("input-notes-text") as HTMLTextAreaElement;
  private readonly btnApplyNotes = document.getElementById("btn-apply-notes") as HTMLButtonElement;
  private readonly inputGithubUrl = document.getElementById("input-github-url") as HTMLInputElement;
  private readonly btnFetchGithub = document.getElementById("btn-fetch-github") as HTMLButtonElement;
  private readonly topicStatusRow = document.getElementById("topic-status-row") as HTMLElement;
  private readonly topicStatusText = document.getElementById("topic-status-text") as HTMLElement;
  private readonly btnGithubPasteFallback = document.getElementById(
    "btn-github-paste-fallback"
  ) as HTMLButtonElement;

  private isFetchingGithub = false;
  private isApplyingNotes = false;
  private pendingTopicLabel: string | null = null;
  private uploadedFileName: string | null = null;
  private uploadedFileContent = "";

  constructor(
    private readonly store: StateStore,
    private readonly wsClient: LocalWsClient
  ) {
    this.wireEvents();
  }

  private wireEvents(): void {
    this.btnFetchGithub.addEventListener("click", () => this.triggerGithubFetch());
    this.inputGithubUrl.addEventListener("keydown", (ev: KeyboardEvent) => {
      if (ev.key === "Enter") {
        ev.preventDefault();
        this.triggerGithubFetch();
      }
    });

    this.btnGithubPasteFallback.addEventListener("click", () => {
      this.showTopicStatus(
        "info",
        "Dán nội dung vào ô dưới rồi bấm Áp dụng ngữ cảnh.",
        false
      );
      this.inputNotesText.focus();
      if (navigator.clipboard?.readText) {
        void navigator.clipboard
          .readText()
          .then((clip) => {
            const cleaned = clip.trim();
            if (cleaned && !this.inputNotesText.value.trim()) {
              this.inputNotesText.value = cleaned;
              this.store.patch({ notesText: cleaned });
            }
          })
          .catch(() => {});
      }
    });

    this.inputNotesFile.addEventListener("change", () => {
      const file = this.inputNotesFile.files?.[0];
      if (!file) return;
      const filename = file.name;
      this.inputNotesFile.value = "";
      void file.text().then((text) => {
        const trimmed = text.trim();
        this.inputNotesText.value = text;
        if (!trimmed) {
          this.showTopicStatus("err", "File trống — vui lòng chọn file có nội dung.", false);
          return;
        }
        this.uploadedFileName = filename;
        this.uploadedFileContent = trimmed;
        this.submitNotesContext(trimmed, filename);
      });
    });

    this.btnApplyNotes.addEventListener("click", () => {
      const notes = this.inputNotesText.value.trim();
      if (!notes) {
        this.showTopicStatus(
          "err",
          "Vui lòng dán ghi chú hoặc tải file .txt/.md trước.",
          false
        );
        this.inputNotesText.focus();
        return;
      }
      const preferred =
        this.uploadedFileName && this.uploadedFileContent === notes
          ? this.uploadedFileName
          : null;
      this.submitNotesContext(notes, extractTopicLabel(notes, preferred));
    });
  }

  private submitNotesContext(notes: string, topicLabel: string): void {
    this.pendingTopicLabel = topicLabel;
    this.store.patch({ notesText: notes });

    if (!this.wsClient.isConnected) {
      this.showTopicStatus(
        "info",
        `Đã đọc đề tài (${topicLabel}) — sẽ tự nạp khi Local Server kết nối.`,
        false
      );
      return;
    }

    this.isApplyingNotes = true;
    this.btnApplyNotes.disabled = true;
    this.btnApplyNotes.textContent = "Đang nạp...";
    this.showTopicStatus("info", "Đang nạp đề tài...", false);
    this.wsClient.sendJson({
      type: "context.set",
      seq: this.wsClient.nextSeq(),
      payload: { notes },
    });
  }

  private showTopicStatus(
    tone: "info" | "ok" | "err",
    text: string,
    showPasteFallback: boolean
  ): void {
    this.topicStatusRow.dataset.tone = tone;
    this.topicStatusRow.setAttribute("role", tone === "err" ? "alert" : "status");
    this.topicStatusText.textContent = text;
    this.topicStatusRow.classList.toggle("hidden", !text);
    this.btnGithubPasteFallback.classList.toggle("hidden", !showPasteFallback);
  }

  private triggerGithubFetch(): void {
    if (this.isFetchingGithub || this.btnFetchGithub.disabled) return;
    let url = this.inputGithubUrl.value.trim();
    if (!url) {
      this.showTopicStatus(
        "err",
        "Vui lòng dán link GitHub Repo (vd: https://github.com/owner/repo).",
        false
      );
      this.inputGithubUrl.focus();
      return;
    }
    if (!this.wsClient.isConnected) {
      this.showTopicStatus(
        "err",
        "Local Server chưa kết nối — hãy mở server hoặc bấm Dán thủ công.",
        true
      );
      return;
    }
    url = url.replace(/\.git\/?$/i, "").replace(/\/+$/, "");
    this.isFetchingGithub = true;
    this.btnFetchGithub.disabled = true;
    this.btnFetchGithub.textContent = "Đang nạp...";
    this.showTopicStatus("info", "Đang nạp đề tài từ GitHub...", false);
    this.wsClient.sendJson({
      type: "github.fetch",
      seq: this.wsClient.nextSeq(),
      payload: {
        url,
        existing_notes: this.inputNotesText.value.trim(),
      },
    });
  }

  notifyReplayingContext(): void {
    const notes = this.store.snapshot.notesText.trim();
    if (!notes) return;
    if (!this.pendingTopicLabel) {
      this.pendingTopicLabel = extractTopicLabel(notes, this.uploadedFileName);
    }
    this.isApplyingNotes = true;
    this.btnApplyNotes.disabled = true;
    this.btnApplyNotes.textContent = "Đang nạp...";
    this.showTopicStatus("info", "Đang nạp đề tài...", false);
  }

  handleContextReady(): void {
    this.isApplyingNotes = false;
    this.btnApplyNotes.disabled = false;
    this.btnApplyNotes.textContent = "Áp dụng ngữ cảnh";
    const notes = this.store.snapshot.notesText.trim();
    if (!notes && !this.pendingTopicLabel) return;
    const label = extractTopicLabel(notes, this.pendingTopicLabel);
    this.pendingTopicLabel = label;
    this.showTopicStatus("ok", `✓ Đã nạp đề tài: ${label}`, false);
  }

  handleGithubFetched(p: GithubFetchedPayload): void {
    this.isFetchingGithub = false;
    this.btnFetchGithub.disabled = false;
    this.btnFetchGithub.textContent = "Tải GitHub";
    if (p.ok && typeof p.notes === "string") {
      this.inputNotesText.value = p.notes;
      this.inputGithubUrl.value = "";
      this.uploadedFileName = null;
      this.uploadedFileContent = "";
      this.store.patch({
        notesText: p.notes,
        ...(Array.isArray(p.vocab) ? { vocabTerms: p.vocab } : {}),
      });
      const rawTitle =
        p.title && p.number
          ? `#${p.number} ${p.title}`
          : p.repo || p.title || "";
      const label = extractTopicLabel(p.notes, rawTitle);
      this.pendingTopicLabel = label;
      this.showTopicStatus("ok", `✓ Đã nạp đề tài: ${label}`, false);
    } else {
      this.showTopicStatus(
        "err",
        p.message_vi || "Không thể tải GitHub. Bấm Dán thủ công để nhập trực tiếp.",
        Boolean(p.fallback_paste ?? true)
      );
    }
  }

  handleWsDisconnected(): void {
    if (this.isFetchingGithub) {
      this.isFetchingGithub = false;
      this.btnFetchGithub.disabled = false;
      this.btnFetchGithub.textContent = "Tải GitHub";
      this.showTopicStatus(
        "err",
        "Mất kết nối Local Server khi đang nạp đề tài — thử lại hoặc bấm Dán thủ công.",
        true
      );
    }
    if (this.isApplyingNotes) {
      this.isApplyingNotes = false;
      this.btnApplyNotes.disabled = false;
      this.btnApplyNotes.textContent = "Áp dụng ngữ cảnh";
      this.showTopicStatus(
        "err",
        "Mất kết nối Local Server — sẽ tự nạp lại khi kết nối phục hồi.",
        false
      );
    }
  }

  clearAll(): void {
    this.inputNotesText.value = "";
    this.inputNotesFile.value = "";
    this.inputGithubUrl.value = "";
    this.isFetchingGithub = false;
    this.isApplyingNotes = false;
    this.pendingTopicLabel = null;
    this.uploadedFileName = null;
    this.uploadedFileContent = "";
    this.btnFetchGithub.disabled = false;
    this.btnFetchGithub.textContent = "Tải GitHub";
    this.btnApplyNotes.disabled = false;
    this.btnApplyNotes.textContent = "Áp dụng ngữ cảnh";
    this.showTopicStatus("info", "", false);
  }
}
