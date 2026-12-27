/**
 * Side Panel reactive state store covering all 6 UX states from `docs/design-guidelines.md`.
 */

import type { BranchOption, ContextHint } from "../shared/protocol";
import type { WsConnectionStatus } from "./ws-client";

export type PanelView = "setup" | "live";

export type LivePhase =
  | "listening"
  | "speaking_active"
  | "speaking_pause_divergent"
  | "speaking_pause_fact_locked"
  | "branch_locked";

export interface ConversationEntry {
  role: "opponent" | "user";
  speaker: string;
  text: string;
  ts: number;
}

export interface SidePanelState {
  view: PanelView;
  livePhase: LivePhase;

  // Step 1 Gates
  inMeeting: boolean;
  micMuted: boolean;
  micGranted: boolean;
  wsStatus: WsConnectionStatus;
  wsStatusMessage: string;
  sttDegraded: boolean;
  sttDegradedMessage: string;
  meetTabCount: number;
  turnEpoch: number;

  // Context & Vocab
  notesText: string;
  vocabTerms: string[];

  // Opponent Caption & Conversation History
  opponentSpeaker: string;
  opponentEn: string;
  opponentVi: string;
  opponentHints: ContextHint[];
  showViTranslation: boolean;
  loopbackEnabled: boolean;
  conversationHistory: ConversationEntry[];

  // Active Teleprompter
  scriptPrefix: string;
  lockedText: string;
  lockedBranchId: number | null;
  lockedConsumedWords: number;
  branchMode: string;
  branches: BranchOption[];
  nextBranchMode: string;
  nextBranches: BranchOption[];
  nextRequestId: string | null;
  branchesVisible: boolean;
  branchesDimmed: boolean;
  proactiveReady: boolean;
  turnComplete: boolean;
  activeRequestId: string | null;
}

export type StateListener = (state: Readonly<SidePanelState>) => void;

export function createInitialState(): SidePanelState {
  return {
    view: "setup",
    livePhase: "listening",
    inMeeting: false,
    micMuted: true,
    micGranted: false,
    wsStatus: "disconnected",
    wsStatusMessage: "Đang tự động kết nối Local Server (127.0.0.1)...",
    sttDegraded: false,
    sttDegradedMessage: "",
    meetTabCount: 0,
    turnEpoch: 0,
    notesText: "",
    vocabTerms: [],
    opponentSpeaker: "Đối phương",
    opponentEn: "Đang lắng nghe đối phương...",
    opponentVi: "",
    opponentHints: [],
    showViTranslation: true,
    loopbackEnabled: true,
    conversationHistory: [],
    scriptPrefix: "",
    lockedText: "",
    lockedBranchId: null,
    lockedConsumedWords: 0,
    branchMode: "",
    branches: [],
    nextBranchMode: "",
    nextBranches: [],
    nextRequestId: null,
    branchesVisible: false,
    branchesDimmed: false,
    proactiveReady: false,
    turnComplete: false,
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
