/**
 * Pre-Meeting Setup controls: notes upload/apply & GitHub Issue/PR context fetcher UI.
 */

import type { WsServerMsg } from "../shared/protocol";
import type { StateStore } from "./state-store";
import type { LocalWsClient } from "./ws-client";

type GithubFetchedPayload = Extract<WsServerMsg, { type: "github.fetched" }>["payload"];

export class PrepControls {
  private readonly inputNotesFile = document.getElementById("input-notes-file") as HTMLInputElement;
  private readonly inputNotesText = document.getElementById("input-notes-text") as HTMLTextAreaElement;
  private readonly btnApplyNotes = document.getElementById("btn-apply-notes") as HTMLButtonElement;
  private readonly inputGithubUrl = document.getElementById("input-github-url") as HTMLInputElement;
  private readonly btnFetchGithub = document.getElementById("btn-fetch-github") as HTMLButtonElement;
  private readonly githubStatusRow = document.getElementById("github-status-row") as HTMLElement;
  private readonly githubStatusText = document.getElementById("github-status-text") as HTMLElement;
  private readonly btnGithubPasteFallback = document.getElementById(
    "btn-github-paste-fallback"
  ) as HTMLButtonElement;

  private isFetchingGithub = false;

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
      this.showGithubStatus(
        "info",
        "Dán nội dung Issue/PR vào ô dưới rồi bấm Áp dụng ngữ cảnh.",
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
      void file.text().then((text) => {
        this.inputNotesText.value = text;
        this.store.patch({ notesText: text });
      });
    });

    this.btnApplyNotes.addEventListener("click", () => {
      const notes = this.inputNotesText.value.trim();
      if (!notes) return;
      const quickTokens = Array.from(
        new Set(
          notes.match(/\b(?:[A-Z]{2,6}-\d{1,6}|[A-Z]{2,8}|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b/g) ?? []
        )
      ).slice(0, 30);
      this.store.patch({ notesText: notes, vocabTerms: quickTokens });
      this.wsClient.sendJson({
        type: "context.set",
        seq: this.wsClient.nextSeq(),
        payload: { notes },
      });
    });
  }

  private showGithubStatus(
    tone: "info" | "ok" | "err",
    text: string,
    showPasteFallback: boolean
  ): void {
    this.githubStatusRow.dataset.tone = tone;
    this.githubStatusRow.setAttribute("role", tone === "err" ? "alert" : "status");
    this.githubStatusText.textContent = tone === "err" && text ? `Cảnh báo: ${text}` : text;
    this.githubStatusRow.classList.toggle("hidden", !text);
    this.btnGithubPasteFallback.classList.toggle("hidden", !showPasteFallback);
  }

  private triggerGithubFetch(): void {
    if (this.isFetchingGithub || this.btnFetchGithub.disabled) return;
    let url = this.inputGithubUrl.value.trim();
    if (!url) {
      this.showGithubStatus(
        "err",
        "Vui lòng dán link GitHub Repo (vd: https://github.com/owner/repo).",
        false
      );
      this.inputGithubUrl.focus();
      return;
    }
    if (!this.wsClient.isConnected) {
      this.showGithubStatus(
        "err",
        "Local Server chưa kết nối — hãy mở server hoặc bấm Dán thủ công.",
        true
      );
      return;
    }
    // Strip trailing `.git` or `/` so pasting `https://github.com/owner/repo` cleanly fetches Issues + 10 Commits
    url = url.replace(/\.git\/?$/i, "").replace(/\/+$/, "");
    this.isFetchingGithub = true;
    this.btnFetchGithub.disabled = true;
    this.btnFetchGithub.textContent = "Đang tải...";
    this.showGithubStatus("info", "Đang tải Issues & 10 Commits gần nhất từ GitHub...", false);
    this.wsClient.sendJson({
      type: "github.fetch",
      seq: this.wsClient.nextSeq(),
      payload: {
        url,
        existing_notes: this.inputNotesText.value.trim(),
      },
    });
  }

  handleGithubFetched(p: GithubFetchedPayload): void {
    this.isFetchingGithub = false;
    this.btnFetchGithub.disabled = false;
    this.btnFetchGithub.textContent = "Tải GitHub";
    if (p.ok && typeof p.notes === "string") {
      this.inputNotesText.value = p.notes;
      this.inputGithubUrl.value = "";
      this.store.patch({
        notesText: p.notes,
        ...(Array.isArray(p.vocab) ? { vocabTerms: p.vocab } : {}),
      });
      const vocabCount = p.vocab_count ?? 0;
      if (p.kind === "commits_list") {
        const count = p.issue_count ?? 0;
        this.showGithubStatus("ok", `Đã tải ${count} commit gần nhất · ${vocabCount} từ vựng.`, false);
      } else if (p.kind === "repo_overview") {
        const issues = p.issue_count ?? 0;
        const commits = p.comment_count ?? 0;
        this.showGithubStatus(
          "ok",
          `Đã tải ${issues} Issue & ${commits} commit · ${vocabCount} từ vựng.`,
          false
        );
      } else if (p.kind === "issues_list" || p.kind === "pulls_list") {
        const count = p.issue_count ?? 0;
        const label = p.kind === "pulls_list" ? "PR" : "Issue";
        this.showGithubStatus("ok", `Đã tải ${count} ${label} · ${vocabCount} từ vựng.`, false);
      } else {
        const kindLabel = p.kind === "pr" ? "PR" : "Issue";
        const labelNum = p.number ? `${kindLabel} #${p.number}` : "GitHub";
        const comments = p.comment_count ?? 0;
        const subSuffix =
          (p.issue_count ?? 1) > 1 ? ` · ${(p.issue_count ?? 1) - 1} sub-issue` : "";
        this.showGithubStatus(
          "ok",
          `Đã tải ${labelNum} (${comments} bình luận${subSuffix} · ${vocabCount} từ vựng).`,
          false
        );
      }
    } else {
      this.showGithubStatus(
        "err",
        p.message_vi || "Không thể tải GitHub Issue/PR. Bấm Dán thủ công để nhập trực tiếp.",
        Boolean(p.fallback_paste ?? true)
      );
    }
  }

  handleWsDisconnected(): void {
    if (!this.isFetchingGithub) return;
    this.isFetchingGithub = false;
    this.btnFetchGithub.disabled = false;
    this.btnFetchGithub.textContent = "Tải GitHub";
    this.showGithubStatus(
      "err",
      "Mất kết nối Local Server khi đang tải GitHub — thử lại hoặc bấm Dán thủ công.",
      true
    );
  }

  clearAll(): void {
    this.inputNotesText.value = "";
    this.inputNotesFile.value = "";
    this.inputGithubUrl.value = "";
    this.isFetchingGithub = false;
    this.btnFetchGithub.disabled = false;
    this.btnFetchGithub.textContent = "Tải GitHub";
    this.showGithubStatus("info", "", false);
  }
}
