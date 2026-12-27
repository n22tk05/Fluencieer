import { create } from 'zustand';
import type {
  ActiveView,
  ConnectionMode,
  InspectorEventEnvelope,
  InspectorSnapshotPayload,
  SessionListItem,
  WsConnectionStatus,
} from '../types/inspector';
import {
  applyEventsBatch,
  createEmptyDerivedState,
  hydrateFromSnapshot,
  replayEventsUpTo,
  type DerivedInspectorData,
} from './reducer';
import { buildDemoSessionEvents } from '../data/demoSession';

const DEFAULT_HTTP_BASE = '';

function resolveWsUrl(): string {
  if (typeof window === 'undefined') return 'ws://127.0.0.1:8766/ws';
  const params = new URLSearchParams(window.location.search);
  const override = params.get('ws');
  if (override) return override;
  if (window.location.protocol === 'http:' || window.location.protocol === 'https:') {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${proto}//${window.location.host}/ws`;
  }
  return 'ws://127.0.0.1:8766/ws';
}

export interface InspectorStoreState {
  activeView: ActiveView;
  mode: ConnectionMode;
  wsStatus: WsConnectionStatus;
  wsError: string | null;

  // Derived data displayed across all 4 views
  data: DerivedInspectorData;

  // Live X-Ray selection state
  selectedTurnId: number | null;
  followLive: boolean;

  // Replay mode state
  sessions: SessionListItem[];
  sessionsLoading: boolean;
  replaySessionId: string | null;
  replayEvents: InspectorEventEnvelope[];
  replayCursor: number; // inclusive index into replayEvents
  replayLoading: boolean;
  replayError: string | null;

  // Actions
  setActiveView: (view: ActiveView) => void;
  setSelectedTurnId: (turnId: number | null) => void;
  setFollowLive: (follow: boolean) => void;

  connectLive: () => void;
  disconnectLive: () => void;
  switchToLive: () => void;
  fetchSessions: () => Promise<void>;
  loadReplaySession: (sessionId: string) => Promise<void>;
  setReplayCursor: (index: number) => void;
  toggleBookmark: (turnId: number, note?: string) => Promise<void>;
  loadDemoMode: () => void;
}

// Module-level socket & rAF queue (outside React render tree)
let activeSocket: WebSocket | null = null;
let reconnectTimer: number | null = null;
let rafHandle: number | null = null;
let pendingEvents: InspectorEventEnvelope[] = [];
let manualClose = false;
let demoMeterTimer: number | null = null;

function stopDemoMeter() {
  if (demoMeterTimer !== null) {
    window.clearInterval(demoMeterTimer);
    demoMeterTimer = null;
  }
}

export const useInspectorStore = create<InspectorStoreState>((set, get) => {
  const flushPendingEvents = () => {
    rafHandle = null;
    if (pendingEvents.length === 0) return;
    const batch = pendingEvents;
    pendingEvents = [];

    const state = get();
    if (state.mode !== 'live') return;

    const nextData = applyEventsBatch(state.data, batch);
    let nextSelectedTurnId = state.selectedTurnId;
    if (state.followLive && nextData.turnOrder.length > 0) {
      nextSelectedTurnId = nextData.turnOrder[nextData.turnOrder.length - 1];
    } else if (nextSelectedTurnId === null && nextData.turnOrder.length > 0) {
      nextSelectedTurnId = nextData.turnOrder[nextData.turnOrder.length - 1];
    }

    set({
      data: nextData,
      selectedTurnId: nextSelectedTurnId,
    });
  };

  const enqueueLiveEvent = (evt: InspectorEventEnvelope) => {
    pendingEvents.push(evt);
    if (rafHandle === null) {
      rafHandle = window.requestAnimationFrame(flushPendingEvents);
    }
  };

  const cleanupSocket = () => {
    if (reconnectTimer !== null) {
      window.clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    if (rafHandle !== null) {
      window.cancelAnimationFrame(rafHandle);
      rafHandle = null;
    }
    pendingEvents = [];
    if (activeSocket) {
      try {
        activeSocket.onopen = null;
        activeSocket.onmessage = null;
        activeSocket.onerror = null;
        activeSocket.onclose = null;
        activeSocket.close();
      } catch {
        // ignore close errors
      }
      activeSocket = null;
    }
  };

  return {
    activeView: 'live',
    mode: 'live',
    wsStatus: 'disconnected',
    wsError: null,

    data: createEmptyDerivedState(),

    selectedTurnId: null,
    followLive: true,

    sessions: [],
    sessionsLoading: false,
    replaySessionId: null,
    replayEvents: [],
    replayCursor: 0,
    replayLoading: false,
    replayError: null,

    setActiveView: (view) => set({ activeView: view }),

    setSelectedTurnId: (turnId) =>
      set((state) => ({
        selectedTurnId: turnId,
        followLive:
          turnId !== null &&
          state.data.turnOrder.length > 0 &&
          turnId === state.data.turnOrder[state.data.turnOrder.length - 1]
            ? state.followLive
            : false,
      })),

    setFollowLive: (follow) =>
      set((state) => ({
        followLive: follow,
        selectedTurnId:
          follow && state.data.turnOrder.length > 0
            ? state.data.turnOrder[state.data.turnOrder.length - 1]
            : state.selectedTurnId,
      })),

    disconnectLive: () => {
      manualClose = true;
      stopDemoMeter();
      cleanupSocket();
      set({ wsStatus: 'disconnected' });
    },

    connectLive: () => {
      stopDemoMeter();
      cleanupSocket();
      manualClose = false;

      const wsUrl = resolveWsUrl();
      set({ mode: 'live', wsStatus: 'connecting', wsError: null });

      try {
        const ws = new WebSocket(wsUrl);
        activeSocket = ws;

        ws.onopen = () => {
          if (activeSocket !== ws) return;
          set({ wsStatus: 'connected', wsError: null });
        };

        ws.onmessage = (msg) => {
          if (activeSocket !== ws) return;
          try {
            const parsed = JSON.parse(String(msg.data)) as {
              type?: string;
              payload?: unknown;
              seq?: number;
              ts_ms?: number;
              session_id?: string;
              turn_id?: number | null;
            };

            if (parsed.type === 'inspector.snapshot') {
              const snapPayload = (parsed.payload ?? {}) as InspectorSnapshotPayload;
              const hydrated = hydrateFromSnapshot(snapPayload);
              const lastTurn =
                hydrated.turnOrder.length > 0
                  ? hydrated.turnOrder[hydrated.turnOrder.length - 1]
                  : null;
              set({
                data: hydrated,
                selectedTurnId: lastTurn,
                followLive: true,
              });
            } else if (parsed.type === 'inspector.wipe' || parsed.type === 'session.wiped') {
              set({
                data: createEmptyDerivedState(),
                selectedTurnId: null,
              });
            } else if (parsed.type) {
              enqueueLiveEvent({
                seq: parsed.seq ?? 0,
                ts_ms: parsed.ts_ms ?? Date.now(),
                session_id: parsed.session_id ?? '',
                turn_id: parsed.turn_id ?? null,
                type: parsed.type,
                payload: (parsed.payload as Record<string, unknown>) ?? {},
              });
            }
          } catch {
            // ignore malformed WS frames
          }
        };

        ws.onerror = () => {
          if (activeSocket !== ws) return;
          set({ wsError: 'Không thể kết nối ws://127.0.0.1:8766/ws' });
        };

        ws.onclose = () => {
          if (activeSocket !== ws) return;
          activeSocket = null;
          set({ wsStatus: 'disconnected' });
          if (!manualClose && get().mode === 'live') {
            reconnectTimer = window.setTimeout(() => {
              if (!manualClose && get().mode === 'live') {
                get().connectLive();
              }
            }, 2500);
          }
        };
      } catch (err) {
        set({
          wsStatus: 'disconnected',
          wsError: err instanceof Error ? err.message : 'WebSocket error',
        });
      }
    },

    switchToLive: () => {
      set({
        mode: 'live',
        replaySessionId: null,
        replayError: null,
      });
      get().connectLive();
    },

    fetchSessions: async () => {
      set({ sessionsLoading: true });
      try {
        const res = await fetch(`${DEFAULT_HTTP_BASE}/api/sessions`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const json = (await res.json()) as { sessions?: SessionListItem[] } | SessionListItem[];
        const list = Array.isArray(json) ? json : json.sessions ?? [];
        set({ sessions: list, sessionsLoading: false });
      } catch {
        set({ sessionsLoading: false });
      }
    },

    loadReplaySession: async (sessionId: string) => {
      manualClose = true;
      stopDemoMeter();
      cleanupSocket();
      set({
        mode: 'replay',
        wsStatus: 'disconnected',
        replaySessionId: sessionId,
        replayLoading: true,
        replayError: null,
      });

      const cleanId = sessionId.endsWith('.jsonl') ? sessionId.slice(0, -6) : sessionId;
      try {
        const res = await fetch(`${DEFAULT_HTTP_BASE}/api/sessions/${encodeURIComponent(cleanId)}.jsonl`);
        if (!res.ok) throw new Error(`Không tải được phiên (${res.status})`);
        const text = await res.text();
        const events: InspectorEventEnvelope[] = [];
        for (const rawLine of text.split(/\r?\n/)) {
          const line = rawLine.trim();
          if (!line) continue;
          try {
            const parsed = JSON.parse(line) as InspectorEventEnvelope;
            if (parsed && parsed.type) events.push(parsed);
          } catch {
            // skip invalid line
          }
        }
        const cursor = Math.max(0, events.length - 1);
        const derived = events.length > 0 ? replayEventsUpTo(events, cursor) : createEmptyDerivedState();
        const lastTurn =
          derived.turnOrder.length > 0 ? derived.turnOrder[derived.turnOrder.length - 1] : null;
        set({
          replayEvents: events,
          replayCursor: cursor,
          replayLoading: false,
          data: derived,
          selectedTurnId: lastTurn,
          followLive: false,
        });
      } catch (err) {
        set({
          replayLoading: false,
          replayError: err instanceof Error ? err.message : 'Lỗi tải file JSONL',
        });
      }
    },

    setReplayCursor: (index: number) => {
      const { replayEvents } = get();
      if (replayEvents.length === 0) return;
      const clamped = Math.max(0, Math.min(replayEvents.length - 1, index));
      const derived = replayEventsUpTo(replayEvents, clamped);
      const lastTurn =
        derived.turnOrder.length > 0 ? derived.turnOrder[derived.turnOrder.length - 1] : null;
      set({
        replayCursor: clamped,
        data: derived,
        selectedTurnId: lastTurn,
      });
    },

    toggleBookmark: async (turnId: number, note?: string) => {
      const state = get();
      const bmRec = state.data.bookmarks[turnId];
      const turnRec = state.data.turnsById[turnId];
      const wasBookmarked = Boolean(bmRec?.bookmarked ?? turnRec?.bookmarked);
      const nextBookmarked = !wasBookmarked;
      const nextNote = note !== undefined ? note : turnRec?.bookmark_note ?? bmRec?.note ?? '';
      const sessionId =
        state.mode === 'replay'
          ? state.replaySessionId ?? state.data.sessionMeta?.session_id
          : state.data.sessionMeta?.session_id;

      // Optimistic local update
      const bmEvent: InspectorEventEnvelope = {
        seq: state.data.lastSeq + 1,
        ts_ms: Date.now(),
        session_id: sessionId || '',
        turn_id: turnId,
        type: 'turn.bookmarked',
        payload: {
          turn_id: turnId,
          bookmarked: nextBookmarked,
          note: nextNote,
        },
      };
      set({
        data: applyEventsBatch(state.data, [bmEvent]),
      });

      if (state.wsStatus === 'demo') return;

      try {
        await fetch(`${DEFAULT_HTTP_BASE}/api/bookmarks`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            session_id: sessionId || undefined,
            turn_id: turnId,
            bookmarked: nextBookmarked,
            note: nextNote,
          }),
        });
      } catch {
        // Keep optimistic state if backend offline
      }
    },

    loadDemoMode: () => {
      manualClose = true;
      cleanupSocket();
      stopDemoMeter();
      const demoEvents = buildDemoSessionEvents();
      const derived = replayEventsUpTo(demoEvents, demoEvents.length - 1);

      // Seed initial realistic audio meter waveform points
      const now = Date.now();
      const samples = [];
      for (let i = 60; i >= 0; i -= 1) {
        const t = i / 6;
        const isPartner = i > 35 && i < 50;
        const isUser = i > 8 && i < 30;
        const noiseFloor = 0.006 + Math.sin(t * 0.5) * 0.0008;
        const micRms = isUser
          ? 0.032 + Math.abs(Math.sin(t * 2.7)) * 0.038
          : noiseFloor + Math.abs(Math.cos(t * 1.3)) * 0.003;
        const partnerRms = isPartner ? 0.041 + Math.abs(Math.sin(t * 2.2)) * 0.028 : 0.001;
        samples.push({
          ts_ms: now - i * 250,
          mic_rms: Number(micRms.toFixed(4)),
          noise_floor: Number(noiseFloor.toFixed(4)),
          snr_ratio: Number((micRms / Math.max(noiseFloor, 0.001)).toFixed(2)),
          mic_is_speech: isUser,
          partner_rms: Number(partnerRms.toFixed(4)),
          wasapi_silence_injected: !isPartner && i % 7 === 0,
          ducking_active: isPartner,
          turn_state: (isUser ? 'SPEAKING' : i <= 8 && i > 4 ? 'THINKING_PAUSE' : 'IDLE') as
            | 'SPEAKING'
            | 'THINKING_PAUSE'
            | 'IDLE',
          silence_ms: i <= 8 && i > 4 ? (9 - i) * 120 : 0,
        });
      }
      derived.audioMeters = samples;
      derived.currentTurnState = 'IDLE';
      derived.currentSilenceMs = 0;

      const lastTurn =
        derived.turnOrder.length > 0 ? derived.turnOrder[derived.turnOrder.length - 1] : null;
      set({
        mode: 'live',
        wsStatus: 'demo',
        wsError: null,
        data: derived,
        replayEvents: demoEvents,
        replayCursor: demoEvents.length - 1,
        selectedTurnId: lastTurn,
        sessions: [
          {
            session_id: 'session-20261226-101500',
            filename: 'session-20261226-101500.jsonl',
            size_bytes: 28412,
            modified_ts: Math.floor(now / 1000),
            turn_count: 2,
            event_count: demoEvents.length,
          },
        ],
      });

      // Gentle live meter tick in demo mode
      let tick = 0;
      demoMeterTimer = window.setInterval(() => {
        tick += 1;
        const st = get();
        if (st.wsStatus !== 'demo' || st.mode !== 'live') {
          stopDemoMeter();
          return;
        }
        const phase = tick % 24;
        const speaking = phase >= 4 && phase <= 13;
        const pause = phase >= 14 && phase <= 16;
        const partner = phase >= 19 && phase <= 22;
        const nf = 0.0062;
        const mic = speaking ? 0.034 + Math.abs(Math.sin(tick * 0.9)) * 0.032 : nf + 0.0015;
        const prms = partner ? 0.038 + Math.abs(Math.cos(tick * 0.8)) * 0.022 : 0.001;
        enqueueLiveEvent({
          seq: st.data.lastSeq + 1,
          ts_ms: Date.now(),
          session_id: 'session-20261226-101500',
          turn_id: null,
          type: 'audio.meter',
          payload: {
            mic_rms: Number(mic.toFixed(4)),
            noise_floor: nf,
            snr_ratio: Number((mic / nf).toFixed(2)),
            mic_is_speech: speaking,
            partner_rms: Number(prms.toFixed(4)),
            wasapi_silence_injected: !partner && tick % 5 === 0,
            ducking_active: partner,
            turn_state: speaking ? 'SPEAKING' : pause ? 'THINKING_PAUSE' : 'IDLE',
            silence_ms: pause ? (phase - 13) * 180 : 0,
          },
        });
      }, 250);
    },
  };
});
