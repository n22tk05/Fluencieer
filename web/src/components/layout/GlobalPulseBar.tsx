import React, { useMemo } from 'react';
import {
  Activity,
  Cpu,
  GitBranch,
  History,
  Radio,
  RefreshCw,
} from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import type { ActiveView } from '../../types/inspector';
import {
  formatFixed,
  formatMs,
  stageShortLabel,
  stageTone,
  toFiniteNumber,
  turnStateLabel,
  turnStateTone,
} from '../../utils/format';
import { StatusDot } from '../common/StatusDot';
import { TermHint } from '../common/TermHint';

const NAV_ITEMS: Array<{ id: ActiveView; label: string; icon: React.ReactNode }> = [
  { id: 'live', label: 'Live X-Ray', icon: <Activity size={13} /> },
  { id: 'graph', label: 'Graph Studio', icon: <GitBranch size={13} /> },
  { id: 'telemetry', label: 'STT & Telemetry Lab', icon: <Cpu size={13} /> },
  { id: 'memory', label: 'Memory & Replay', icon: <History size={13} /> },
];

export const GlobalPulseBar: React.FC = () => {
  const activeView = useInspectorStore((s) => s.activeView);
  const setActiveView = useInspectorStore((s) => s.setActiveView);
  const mode = useInspectorStore((s) => s.mode);
  const wsStatus = useInspectorStore((s) => s.wsStatus);
  const data = useInspectorStore((s) => s.data);
  const sessions = useInspectorStore((s) => s.sessions);
  const replaySessionId = useInspectorStore((s) => s.replaySessionId);
  const switchToLive = useInspectorStore((s) => s.switchToLive);
  const loadReplaySession = useInspectorStore((s) => s.loadReplaySession);
  const fetchSessions = useInspectorStore((s) => s.fetchSessions);

  const budget = data.latestMemory?.token_budget;
  const totalTokens = toFiniteNumber(budget?.total) ?? 0;
  const limitTokens = toFiniteNumber(budget?.limit) ?? toFiniteNumber(data.sessionMeta?.ctx_per_slot) ?? 2048;

  const avgKvHit = useMemo(() => {
    for (let i = data.turnOrder.length - 1; i >= 0; i -= 1) {
      const turn = data.turnsById[data.turnOrder[i]];
      if (turn?.branches?.slots?.length) {
        const vals = turn.branches.slots
          .map((s) => toFiniteNumber(s.llama_timings?.kv_hit_pct))
          .filter((v): v is number => v !== null);
        if (vals.length > 0) {
          return vals.reduce((a, b) => a + b, 0) / vals.length;
        }
      }
    }
    return null;
  }, [data.turnOrder, data.turnsById]);

  const vramMb = toFiniteNumber(data.latestHealth?.vram_mb);
  const maxVramMb = toFiniteNumber(data.latestHealth?.max_vram_mb) ?? toFiniteNumber(data.sessionMeta?.max_vram_mb) ?? 2800;
  const vramDanger = vramMb !== null && vramMb > maxVramMb * 0.92;

  const connLabel =
    mode === 'replay'
      ? 'Chế độ Replay'
      : wsStatus === 'connected'
        ? 'Trực tiếp :8766'
        : wsStatus === 'demo'
          ? 'Dữ liệu mẫu (?demo=1)'
          : wsStatus === 'connecting'
            ? 'Đang kết nối :8766...'
            : 'Mất kết nối :8766';

  const connTone =
    mode === 'replay'
      ? 'blue'
      : wsStatus === 'connected' || wsStatus === 'demo'
        ? 'green'
        : wsStatus === 'connecting'
          ? 'amber'
          : 'red';

  const pinnedPct = budget ? Math.min(100, (budget.pinned / limitTokens) * 100) : 0;
  const digestPct = budget ? Math.min(100, (budget.digest / limitTokens) * 100) : 0;
  const recentPct = budget ? Math.min(100, (budget.recent_turns / limitTokens) * 100) : 0;
  const subgraphPct = budget ? Math.min(100, (budget.subgraph / limitTokens) * 100) : 0;

  const extConnected = data.latestHealth?.extension_ws_connected;
  const sttUserConnected = data.sttStatus.user?.connected;
  const sttUserEngine = data.sttStatus.user?.engine || data.sessionMeta?.stt_user_engine || 'Deepgram';
  const llamaReady =
    data.latestHealth?.llama_status === 'ready' || data.latestHealth?.llama_status === 'running';
  const wasapiRunning = data.audioDevice?.running;

  return (
    <header className="pulse-header">
      <div className="pulse-row">
        <div className="pulse-brand">
          <span className="pulse-title">Fluencieer White-Box Inspector</span>
          <span className="metric-divider" />
          <div className="seg-group" role="group" aria-label="Chế độ hoạt động">
            <button
              type="button"
              className={`seg-btn ${mode === 'live' ? 'active' : ''}`}
              onClick={switchToLive}
            >
              <Radio size={11} />
              <span>Trực tiếp</span>
            </button>
            <button
              type="button"
              className={`seg-btn ${mode === 'replay' ? 'active' : ''}`}
              onClick={() => {
                fetchSessions();
                if (replaySessionId) {
                  loadReplaySession(replaySessionId);
                } else if (sessions.length > 0) {
                  loadReplaySession(sessions[0].session_id);
                } else {
                  setActiveView('memory');
                }
              }}
            >
              <History size={11} />
              <span>Phát lại</span>
            </button>
          </div>

          {mode === 'replay' && (
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <select
                className="select"
                aria-label="Chọn phiên phát lại JSONL"
                value={replaySessionId || ''}
                onChange={(e) => {
                  if (e.target.value) loadReplaySession(e.target.value);
                }}
                style={{ maxWidth: 168 }}
              >
                <option value="">Chọn tệp .jsonl...</option>
                {sessions.map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.filename} ({s.turn_count ?? '?'} lượt)
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="btn btn-sm"
                title="Làm mới danh sách phiên"
                onClick={fetchSessions}
              >
                <RefreshCw size={11} />
              </button>
            </div>
          )}

          <span className="metric-inline" style={{ marginLeft: 4 }}>
            <StatusDot tone={connTone} label={connLabel} />
          </span>
        </div>

        <div className="pulse-metrics">
          <div className="metric-inline">
            <TermHint term="Stage" label="Giai đoạn:" />
            <StatusDot
              tone={stageTone(data.currentStage)}
              label={stageShortLabel(data.currentStage)}
            />
          </div>

          <span className="metric-divider" />

          <div className="metric-inline">
            <span>Lượt nói:</span>
            <StatusDot
              tone={turnStateTone(data.currentTurnState)}
              label={turnStateLabel(data.currentTurnState)}
            />
            {data.currentSilenceMs > 0 && (
              <span className="mono text-amber">({formatMs(data.currentSilenceMs)})</span>
            )}
          </div>

          <span className="metric-divider" />

          <div
            className="metric-inline"
            title={
              budget
                ? `Pinned ${budget.pinned} · Digest ${budget.digest} · Recent ${budget.recent_turns} · Subgraph ${budget.subgraph} / ${limitTokens}`
                : 'Ngân sách ngữ cảnh 2048 token'
            }
          >
            <span>Token</span>
            <div className="token-bar-wrap">
              <div className="token-bar-track">
                <div className="token-seg-pinned" style={{ width: `${pinnedPct}%` }} />
                <div className="token-seg-digest" style={{ width: `${digestPct}%` }} />
                <div className="token-seg-recent" style={{ width: `${recentPct}%` }} />
                <div className="token-seg-subgraph" style={{ width: `${subgraphPct}%` }} />
              </div>
              <strong className={`mono ${totalTokens > limitTokens * 0.92 ? 'text-amber' : ''}`}>
                {totalTokens}/{limitTokens}
              </strong>
            </div>
          </div>

          <span className="metric-divider" />

          <div className="metric-inline">
            <TermHint term="VRAM" label="VRAM" />
            <strong className={`mono ${vramDanger ? 'text-red' : ''}`}>
              {vramMb !== null ? `${Math.round(vramMb)}/${Math.round(maxVramMb)} MB` : '—'}
            </strong>
          </div>

          <span className="metric-divider" />

          <div className="metric-inline">
            <TermHint term="KV" label="KV Hit" />
            <strong
              className={`mono ${
                avgKvHit === null ? '' : avgKvHit >= 80 ? 'text-green' : avgKvHit >= 50 ? 'text-amber' : 'text-red'
              }`}
            >
              {avgKvHit !== null ? `${formatFixed(avgKvHit, 1)}%` : '—'}
            </strong>
          </div>
        </div>
      </div>

      <div className="nav-row">
        <nav className="nav-tabs" aria-label="Khu vực kiểm tra">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`nav-tab ${activeView === item.id ? 'active' : ''}`}
              onClick={() => setActiveView(item.id)}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="nav-connections" aria-label="Trạng thái kết nối thành phần">
          <StatusDot
            tone={extConnected ? 'green' : extConnected === false ? 'red' : 'muted'}
            label="Extension"
          />
          <StatusDot
            tone={sttUserConnected ? 'green' : sttUserConnected === false ? 'amber' : 'muted'}
            label={`STT: ${sttUserEngine}`}
          />
          <StatusDot
            tone={llamaReady ? 'green' : data.latestHealth?.llama_status ? 'amber' : 'muted'}
            label={`Llama: ${data.latestHealth?.llama_status || 'chờ'}`}
          />
          <StatusDot
            tone={wasapiRunning ? 'green' : wasapiRunning === false ? 'amber' : 'muted'}
            label="WASAPI"
          />
        </div>
      </div>
    </header>
  );
};
