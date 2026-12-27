import React, { useEffect } from 'react';
import { FolderOpen, Play, RefreshCw, SkipBack, SkipForward } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatBytes, formatFixed, formatTime, toFiniteNumber } from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';
import { TermHint } from '../common/TermHint';
import { DigestDiff } from './DigestDiff';

export const MemoryReplayView: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const mode = useInspectorStore((s) => s.mode);
  const sessions = useInspectorStore((s) => s.sessions);
  const sessionsLoading = useInspectorStore((s) => s.sessionsLoading);
  const replaySessionId = useInspectorStore((s) => s.replaySessionId);
  const replayEvents = useInspectorStore((s) => s.replayEvents);
  const replayCursor = useInspectorStore((s) => s.replayCursor);
  const replayLoading = useInspectorStore((s) => s.replayLoading);
  const replayError = useInspectorStore((s) => s.replayError);

  const fetchSessions = useInspectorStore((s) => s.fetchSessions);
  const loadReplaySession = useInspectorStore((s) => s.loadReplaySession);
  const setReplayCursor = useInspectorStore((s) => s.setReplayCursor);
  const switchToLive = useInspectorStore((s) => s.switchToLive);

  useEffect(() => {
    if (sessions.length === 0) {
      fetchSessions();
    }
  }, [sessions.length, fetchSessions]);

  const currentReplayEvent =
    replayEvents.length > 0 ? replayEvents[Math.min(replayCursor, replayEvents.length - 1)] : null;
  const budget = data.latestMemory?.token_budget;
  const recentTurns = data.turnOrder.map((id) => data.turnsById[id]).filter(Boolean);

  return (
    <div className="memory-layout">
      {/* Primary Replay Scrubber & Session JSONL Bar */}
      <section className="bento-card" style={{ flex: '0 0 auto' }} aria-label="Thanh tua thời gian phát lại phiên">
        <SectionHeader
          title="Phát lại phiên (.jsonl) & Thanh tua trạng thái (Timeline Scrubber)"
          termHint="JSONL"
          meta={
            replayEvents.length > 0 ? (
              <span className="mono">
                Sự kiện {replayCursor + 1} / {replayEvents.length}
                {currentReplayEvent ? ` · ${currentReplayEvent.type} (${formatTime(currentReplayEvent.ts_ms)})` : ''}
              </span>
            ) : (
              <span>Chế độ: {mode === 'replay' ? 'Phát lại' : 'Đang trực tiếp'}</span>
            )
          }
          actions={
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              {mode === 'replay' && (
                <button type="button" className="btn btn-sm" onClick={switchToLive}>
                  <Play size={11} />
                  <span>Quay lại trực tiếp</span>
                </button>
              )}
              <button
                type="button"
                className="btn btn-sm"
                onClick={fetchSessions}
                disabled={sessionsLoading}
              >
                <RefreshCw size={11} />
                <span>Tải danh sách phiên</span>
              </button>
            </div>
          }
        />

        <div className="bento-card-body">
          {replayError && <div className="text-red" style={{ fontSize: 12, marginBottom: 8 }}>Lỗi: {replayError}</div>}

          {/* Interactive Scrubber */}
          <div className="flat-section">
            {replayEvents.length > 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-label="Lùi 1 sự kiện"
                    onClick={() => setReplayCursor(replayCursor - 1)}
                    disabled={replayCursor <= 0}
                  >
                    <SkipBack size={12} />
                  </button>
                  <input
                    type="range"
                    className="scrubber-range"
                    aria-label="Thanh tua sự kiện phiên"
                    min={0}
                    max={Math.max(0, replayEvents.length - 1)}
                    value={replayCursor}
                    onChange={(e) => setReplayCursor(Number(e.target.value))}
                  />
                  <button
                    type="button"
                    className="btn btn-sm"
                    aria-label="Tiến 1 sự kiện"
                    onClick={() => setReplayCursor(replayCursor + 1)}
                    disabled={replayCursor >= replayEvents.length - 1}
                  >
                    <SkipForward size={12} />
                  </button>
                </div>
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    fontSize: 11.5,
                    color: 'var(--text-secondary)',
                    flexWrap: 'wrap',
                    gap: 10,
                  }}
                >
                  <span>
                    Trạng thái tại mốc này: <strong className="mono text-primary">{data.turnOrder.length} lượt</strong> ·{' '}
                    <strong className="mono text-primary">{data.digestHistory.length} bản Digest</strong> ·{' '}
                    Token: <strong className="mono text-primary">{budget ? `${budget.total}/${budget.limit}` : '—'}</strong>
                  </span>
                  <span className="text-muted">
                    Kéo thanh tua để tái dựng tức thì độ phủ Graph, Ngân sách 2048, Digest và Dòng thời gian.
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-secondary" style={{ fontSize: 12 }}>
                Chọn một tệp <span className="mono">session-*.jsonl</span> bên dưới để kích hoạt thanh tua thời gian (Timeline Scrubber).
              </div>
            )}
          </div>

          {/* Flat Session File Table (no inner bordered wrapper box) */}
          <div className="flat-section" style={{ paddingBottom: 0 }}>
            <div style={{ maxHeight: 126, overflow: 'auto' }}>
              {sessions.length === 0 ? (
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  {sessionsLoading ? 'Đang quét local-server/session_logs/...' : 'Chưa tìm thấy tệp phiên .jsonl nào từ GET /api/sessions.'}
                </div>
              ) : (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Tệp phiên (.jsonl)</th>
                      <th>Kích thước</th>
                      <th>Số lượt</th>
                      <th>Sự kiện</th>
                      <th style={{ width: 110 }}>Thao tác</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sessions.map((s) => {
                      const active = replaySessionId === s.session_id;
                      return (
                        <tr key={s.session_id}>
                          <td className="mono">
                            <strong className={active ? 'text-blue' : ''}>{s.filename}</strong>
                          </td>
                          <td className="mono text-secondary">{formatBytes(s.size_bytes)}</td>
                          <td className="mono">{s.turn_count ?? '—'}</td>
                          <td className="mono">{s.event_count ?? '—'}</td>
                          <td>
                            <button
                              type="button"
                              className={`btn btn-sm ${active ? 'btn-active' : ''}`}
                              disabled={replayLoading}
                              onClick={() => loadReplaySession(s.session_id)}
                            >
                              <FolderOpen size={11} />
                              <span>{active ? 'Đang xem' : 'Mở Replay'}</span>
                            </button>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Main 2-Column Bento: Running Digest Diff (56%) + Token Budget & Eviction Log (44%) */}
      <div className="memory-bento-grid">
        <section className="bento-card" aria-label="Tiến hóa Running Digest">
          <SectionHeader
            title="Tiến hóa Running Digest (Trước → Sau)"
            termHint="Digest"
            meta={<span className="mono">{data.digestHistory.length} lần cập nhật</span>}
          />
          <div className="bento-card-body">
            <DigestDiff records={data.digestHistory} />
          </div>
        </section>

        <section className="bento-card" aria-label="Ngân sách 2048 Token và Nhật ký Eviction">
          <SectionHeader
            title="Ngân sách 2048 Token, Recent Turns & Eviction"
            termHint="Eviction"
            meta={
              <span className="mono">
                Đã nén {data.latestMemory?.compressed_turn_count ?? 0} · Gần đây {data.latestMemory?.recent_turns_count ?? 0}
              </span>
            }
          />
          <div className="bento-card-body">
            {/* Exact Token Breakdown */}
            <div className="flat-section">
              <div className="flat-section-title">
                <TermHint
                  term="Pinned"
                  label={`Phân bổ ngân sách Token (${budget ? `${budget.total} / ${budget.limit}` : 'Chưa có dữ liệu'})`}
                />
              </div>
              {budget ? (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Thành phần ngữ cảnh</th>
                      <th>Token</th>
                      <th>Tỷ trọng</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[
                      { label: 'Pinned (Hệ thống + Top 15 từ khóa)', val: budget.pinned },
                      { label: 'Running Digest (Tóm tắt trượt)', val: budget.digest },
                      { label: 'Recent Turns (Các lượt gần nhất)', val: budget.recent_turns },
                      { label: '1-hop Subgraph (Đồ thị tri thức)', val: budget.subgraph },
                      { label: 'Spoken Prefix (Lời đang nói dở)', val: budget.spoken_prefix },
                      { label: 'Slot Tail (Đuôi lệnh từng Slot)', val: budget.slot_tail },
                      { label: 'n_predict (Dự trữ đầu ra)', val: budget.n_predict },
                    ].map((row) => (
                      <tr key={row.label}>
                        <td>{row.label}</td>
                        <td className="mono"><strong>{toFiniteNumber(row.val) ?? 0}</strong></td>
                        <td className="mono text-secondary">
                          {formatFixed(((toFiniteNumber(row.val) ?? 0) / Math.max(toFiniteNumber(budget.limit) ?? 2048, 1)) * 100, 1)}%
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="text-muted">Chưa nhận được sự kiện memory.snapshot.</div>
              )}
            </div>

            {/* Eviction Log */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span>Nhật ký đẩy lượt cũ (Eviction Log — {data.evictions.length})</span>
              </div>
              {data.evictions.length === 0 ? (
                <div className="text-muted" style={{ fontSize: 12 }}>Chưa có sự kiện đẩy lượt cũ khỏi Recent Turns.</div>
              ) : (
                <div>
                  {data.evictions.map((ev, idx) => (
                    <div
                      key={idx}
                      className="flat-row"
                      style={{
                        fontSize: 12,
                        display: 'flex',
                        justifyContent: 'space-between',
                      }}
                    >
                      <span>
                        Đẩy <strong className="mono text-amber">{ev.evicted_count}</strong> lượt (
                        <strong className="mono">{ev.evicted_tokens}</strong> tok) → còn{' '}
                        <strong className="mono">{ev.new_recent_tokens}</strong> tok
                      </span>
                      <span className="mono text-muted">{formatTime(ev.ts_ms)}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Recent Turns Compact List */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span>Tóm lược các lượt gần đây ({recentTurns.length})</span>
              </div>
              {recentTurns.length === 0 ? (
                <div className="text-muted" style={{ fontSize: 12 }}>Chưa có lượt hội thoại nào.</div>
              ) : (
                <div>
                  {recentTurns.slice(-8).map((t) => (
                    <div key={t.turn_id} className="flat-row" style={{ fontSize: 12 }}>
                      <strong className="mono text-blue">#{t.turn_id}</strong>{' '}
                      <span className="text-secondary">{t.user_clean_text || t.partner_text_en || '—'}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
