/**
 * Side Panel reactive state store covering all 6 UX states from `docs/design-guidelines.md`.
 */

import type { BranchOption } from "../shared/protocol";
import type { WsConnectionStatus } from "./ws-client";

export type PanelView = "setup" | "live";

export type LivePhase =
  | "listening"
  | "speaking_active"
  | "speaking_pause_divergent"
  | "speaking_pause_fact_locked"
  | "branch_locked";

export interface SidePanelState {
  view: PanelView;
  livePhase: LivePhase;

  // Step 1 Gates
  inMeeting: boolean;
  micMuted: boolean;
  ccEnabled: boolean;
  micGranted: boolean;
  wsStatus: WsConnectionStatus;
  wsStatusMessage: string;
  sttDegraded: boolean;
  sttDegradedMessage: string;
  domDrift: boolean;
  meetTabCount: number;
  turnEpoch: number;

  // Context & Vocab
  notesText: string;
  vocabTerms: string[];

  // Opponent Caption
  opponentSpeaker: string;
  opponentEn: string;
  opponentVi: string;
  showViTranslation: boolean;

  // Active Teleprompter
  scriptPrefix: string;
  lockedText: string;
  lockedBranchId: number | null;
  branchMode: string;
  branches: BranchOption[];
  branchesVisible: boolean;
  branchesDimmed: boolean;
  activeRequestId: string | null;
}

export type StateListener = (state: Readonly<SidePanelState>) => void;

export function createInitialState(): SidePanelState {
  return {
    view: "setup",
    livePhase: "listening",
    inMeeting: false,
    micMuted: true,
    ccEnabled: false,
    micGranted: false,
    wsStatus: "disconnected",
    wsStatusMessage: "Mở ứng dụng Fluencieer Local Server để lấy mã 6 ký tự.",
    sttDegraded: false,
    sttDegradedMessage: "",
    domDrift: false,
    meetTabCount: 0,
    turnEpoch: 0,
    notesText: "",
    vocabTerms: [],
    opponentSpeaker: "Đối phương",
    opponentEn: "Chờ phụ đề tiếng Anh từ Google Meet...",
    opponentVi: "",
    showViTranslation: true,
    scriptPrefix: "",
    lockedText: "",
    lockedBranchId: null,
    branchMode: "",
    branches: [],
    branchesVisible: false,
    branchesDimmed: false,
    activeRequestId: null,
  };
}

export class StateStore {
  private state: SidePanelState = createInitialState();
  private readonly listeners = new Set<StateListener>();

  get snapshot(): Readonly<SidePanelState> {
    return this.state;
  }

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    listener(this.state);
    return () => this.listeners.delete(listener);
  }

  patch(partial: Partial<SidePanelState>): void {
    this.state = { ...this.state, ...partial };
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }
}
