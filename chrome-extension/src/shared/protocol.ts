/**
 * Shared discriminated union IPC contracts across:
 * - background.ts (MV3 Service Worker)
 * - content-meet.ts (Google Meet DOM & key relay)
 * - sidepanel/* (WS client, AudioWorklet host, surgical DOM renderer)
 * - local-server ws://127.0.0.1 protocol
 */

export type SecretKeyName = "gemini_api_key" | "github_pat";

export interface SecretEntryStatus {
  configured: boolean;
  source: "keychain" | "env" | "none";
}

export type SecretsStatusMap = Record<SecretKeyName, SecretEntryStatus>;

export interface BranchOption {
  id: number;
  en: string;
  gloss: string;
  speakable: boolean;
  speak_reason: string;
  is_ending?: boolean;
}

export interface MeetStatePayload {
  inMeeting: boolean;
  micMuted: boolean;
  ccEnabled: boolean;
  domDrift: boolean;
  tabId?: number;
  meetTabCount?: number;
}

/* ---------------- Extension Internal Messages ---------------- */

export interface MeetStateMsg {
  type: "MEET_STATE";
  payload: MeetStatePayload;
}

export interface CaptionUpdateMsg {
  type: "CAPTION_UPDATE";
  payload: {
    speaker: string;
    text: string;
    isFinal: boolean;
    ts: number;
  };
}

export interface KeyRelayMsg {
  type: "KEY_RELAY";
  payload: {
    branchIndex: 1 | 2 | 3;
    source: "meet_keydown" | "chrome_command";
  };
}

export interface BranchesVisibleMsg {
  type: "BRANCHES_VISIBLE";
  payload: {
    visible: boolean;
  };
}

export interface VadSpeechStartMsg {
  type: "VAD_SPEECH_START";
  payload: {
    ts: number;
  };
}

export interface VadSpeechEndMsg {
  type: "VAD_SPEECH_END";
  payload: {
    ts: number;
  };
}

export interface RebindMeetTabMsg {
  type: "REBIND_MEET_TAB";
}

export interface QueryMeetStateMsg {
  type: "QUERY_MEET_STATE";
}

export interface RequestMicPermissionMsg {
  type: "REQUEST_MIC_PERMISSION";
}

export interface MicPermissionGrantedMsg {
  type: "MIC_PERMISSION_GRANTED";
}

export interface MeetTabClosedMsg {
  type: "MEET_TAB_CLOSED";
  payload: {
    tabId: number;
  };
}

export interface MeetSpeechActivityMsg {
  type: "MEET_SPEECH_ACTIVITY";
  payload: {
    speaking: boolean;
    source: "self_caption" | "self_tile";
    ts: number;
  };
}

export interface RequestTabCaptureIdMsg {
  type: "REQUEST_TAB_CAPTURE_ID";
}

export type ExtensionMsg =
  | MeetStateMsg
  | CaptionUpdateMsg
  | KeyRelayMsg
  | BranchesVisibleMsg
  | VadSpeechStartMsg
  | VadSpeechEndMsg
  | RebindMeetTabMsg
  | QueryMeetStateMsg
  | RequestMicPermissionMsg
  | MicPermissionGrantedMsg
  | MeetTabClosedMsg
  | MeetSpeechActivityMsg
  | RequestTabCaptureIdMsg;

/* ---------------- Local Server WebSocket Protocol ---------------- */

export type WsClientMsg =
  | { type: "auth.auto" }
  | { type: "auth.pair"; code: string }
  | { type: "auth.token"; token: string }
  | { type: "ping"; seq: number }
  | { type: "diagnostics.summary"; seq: number }
  | {
      type: "context.set";
      seq: number;
      payload: {
        notes?: string;
        summary?: string;
        vocab?: string[];
        gloss_overlay?: Record<string, string>;
      };
    }
  | {
      type: "vocab.update";
      seq: number;
      payload: {
        vocab?: string[];
        gloss_overlay?: Record<string, string>;
      };
    }
  | { type: "turn.opponent"; seq?: number; payload: { text: string } }
  | { type: "turn.user_delta"; seq?: number; payload: { spoken_prefix: string } }
  | { type: "turn.end"; seq: number; payload: { final_text?: string } }
  | {
      type: "pause.trigger";
      seq: number;
      payload: { request_id: string; spoken_prefix: string };
    }
  | {
      type: "branch.lock";
      seq: number;
      payload: { branch_id: number; text: string; spoken_prefix?: string; is_ending?: boolean };
    }
  | { type: "stt.prewarm"; seq: number; payload: { start_loopback?: boolean } }
  | { type: "stt.retry"; seq: number; payload: Record<string, never> }
  | { type: "loopback.start"; seq: number; payload: Record<string, never> }
  | { type: "loopback.stop"; seq: number; payload: Record<string, never> }
  | { type: "translation.toggle"; seq: number; payload: { enabled: boolean } }
  | { type: "github.fetch"; seq: number; payload: { url: string; existing_notes?: string } }
  | { type: "secrets.status"; seq: number; payload: Record<string, never> }
  | { type: "secrets.set"; seq: number; payload: { name: SecretKeyName; value: string } }
  | { type: "secrets.delete"; seq: number; payload: { name: SecretKeyName } }
  | { type: "session.export"; seq: number; payload: Record<string, never> }
  | { type: "session.reset"; seq: number; payload: Record<string, never> }
  | { type: "session.end"; seq: number; payload: Record<string, never> };

export type WsServerMsg =
  | { type: "auth.ok"; token?: string; protocol_version: number }
  | { type: "pong"; seq?: number }
  | {
      type: "context.ack";
      seq?: number;
      payload: {
        summary_tokens: number;
        vocab_count: number;
        vocab?: string[];
        context_version: number;
      };
    }
  | {
      type: "vocab.ack";
      seq?: number;
      payload: {
        vocab_count: number;
        vocab?: string[];
        context_version: number;
      };
    }
  | {
      type: "turn.ack";
      seq?: number;
      payload: { evicted_turns: number; window_tokens: number };
    }
  | {
      type: "branch.partial";
      payload: { request_id: string; branch_id: number; en: string };
    }
  | {
      type: "branch.result";
      seq?: number;
      payload: {
        request_id: string;
        mode: string;
        branches: BranchOption[];
        topk_ms: number;
        decode_ms: number;
        total_ms: number;
        max_overlap: number;
        cancelled: boolean;
        chained?: boolean;
        proactive?: boolean;
        turn_complete?: boolean;
      };
    }
  | {
      type: "branch.locked";
      seq?: number;
      payload: {
        branch_id?: number;
        turn_epoch?: number;
        abort_ms: number;
        next_request_id?: string | null;
        turn_complete?: boolean;
      };
    }
  | {
      type: "branch.error";
      seq?: number;
      payload: { request_id: string; code: string };
    }
  | {
      type: "opponent.caption";
      payload: {
        speaker: string;
        text: string;
        is_final: boolean;
        latency_ms?: number;
      };
    }
  | {
      type: "opponent.translation";
      payload: { text_vi: string; latency_ms?: number };
    }
  | {
      type: "session.wiped";
      seq?: number;
      payload: { wipe_ms: number };
    }
  | {
      type: "session.exported";
      seq?: number;
      payload: { filename: string; content: string; saved_path?: string };
    }
  | {
      type: "stt.delta";
      payload: {
        turn_epoch: number;
        text: string;
        live_text?: string;
        is_final: boolean;
        is_first_interim: boolean;
        echo_consumed: boolean;
      };
    }
  | {
      type: "voice.lock";
      payload: {
        turn_epoch: number;
        branch_id: number;
        text: string;
        prefix?: string;
        display_script?: string;
        next_request_id?: string | null;
        turn_complete?: boolean;
      };
    }
  | {
      type: "off.script";
      payload: {
        turn_epoch: number;
        word: string;
        text: string;
      };
    }
  | {
      type: "on.script";
      payload: {
        turn_epoch: number;
        text: string;
      };
    }
  | {
      type: "stt.degraded";
      payload: {
        degraded: boolean;
        code: string;
      };
    }
  | {
      type: "sidecar.status";
      payload: { state: "unhealthy" | "recovered" | "exhausted" };
    }
  | {
      type: "github.fetched";
      seq?: number;
      payload: {
        ok: boolean;
        repo?: string;
        kind?: string;
        number?: number;
        title?: string;
        comment_count?: number;
        issue_count?: number;
        notes?: string;
        summary_tokens?: number;
        vocab_count?: number;
        vocab?: string[];
        chunks_indexed?: number;
        context_version?: number;
        latency_ms?: number;
        error_code?: string;
        message_vi?: string;
        fallback_paste?: boolean;
      };
    }
  | {
      type: "secrets.status";
      seq?: number;
      payload: SecretsStatusMap;
    }
  | {
      type: "secrets.updated";
      seq?: number;
      payload: {
        ok: boolean;
        name: string;
        message_vi?: string;
        status?: SecretsStatusMap;
      };
    }
  | {
      type: "diagnostics.summary";
      seq?: number;
      payload: Record<string, unknown>;
    }
  | { type: "error"; code: string };
