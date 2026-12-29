import React, { useMemo, useState } from 'react';
import { Bookmark, Check, Copy } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatMs, formatScore, formatTime, stageShortLabel } from '../../utils/format';
import { buildTurnCardSnapshotText } from '../../utils/snapshotExport';
import { SectionHeader } from '../common/SectionHeader';
import { TermHint } from '../common/TermHint';
import { buildTurnMilestones } from './SegmentTimelineStrip';

type TimelineFilter = 'all' | 'miss' | 'silence' | 'bookmarked' | 'dropped';

export const TurnTimeline: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const selectedTurnId = useInspectorStore((s) => s.selectedTurnId);
  const setSelectedTurnId = useInspectorStore((s) => s.setSelectedTurnId);
  const toggleBookmark = useInspectorStore((s) => s.toggleBookmark);

  const [filter, setFilter] = useState<TimelineFilter>('all');
  const [copiedTurnId, setCopiedTurnId] = useState<number | null>(null);

  const allTurns = useMemo(
    () => data.turnOrder.map((id) => data.turnsById[id]).filter(Boolean),
    [data.turnOrder, data.turnsById],
  );

  const filteredTurns = useMemo(() => {
    return allTurns.filter((turn) => {
      if (filter === 'miss') return Boolean(turn.adoption?.is_ai_miss);
      if (filter === 'silence') {
        return Boolean(
          turn.silence_gate?.abstained ||
            turn.branches?.abstained ||
            turn.branches?.mode === 'SILENCE',
        );
      }
      if (filter === 'bookmarked') return Boolean(turn.bookmarked);
      if (filter === 'dropped') {
        return Boolean(turn.branches?.slots?.some((s) => s.anti_repeat?.dropped));
      }
      return true;
    });
  }, [allTurns, filter]);

  const handleCopySnapshot = async (e: React.MouseEvent, turnId: number) => {
    e.stopPropagation();
    const turn = data.turnsById[turnId];
    if (!turn) return;
    const text = buildTurnCardSnapshotText(turn);
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement('textarea');
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    }
    setCopiedTurnId(turnId);
    window.setTimeout(() => {
      setCopiedTurnId((cur) => (cur === turnId ? null : cur));
    }, 1800);
  };

  return (
    <section className="bento-card" aria-label="Dòng thời gian hội thoại">
      <SectionHeader
        title="Dòng thời gian lượt nói"
        meta={
          <span className="mono">
            {filteredTurns.length}/{allTurns.length}
          </span>
        }
        actions={
          <div className="seg-group" role="group" aria-label="Lọc lượt nói">
            <button
              type="button"
              className={`seg-btn ${filter === 'all' ? 'active' : ''}`}
              onClick={() => setFilter('all')}
            >
              Tất cả
            </button>
            <button
              type="button"
              className={`seg-btn ${filter === 'miss' ? 'active' : ''}`}
              onClick={() => setFilter('miss')}
            >
              AI trượt
            </button>
            <button
              type="button"
              className={`seg-btn ${filter === 'silence' ? 'active' : ''}`}
              onClick={() => setFilter('silence')}
            >
              Im lặng
            </button>
            <button
              type="button"
              className={`seg-btn ${filter === 'bookmarked' ? 'active' : ''}`}
              onClick={() => setFilter('bookmarked')}
            >
              Đã ghim
            </button>
            <button
              type="button"
              className={`seg-btn ${filter === 'dropped' ? 'active' : ''}`}
              onClick={() => setFilter('dropped')}
            >
              Có nhánh loại
            </button>
          </div>
        }
      />

      <div className="bento-card-body no-pad">
        {filteredTurns.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-title">
              {allTurns.length === 0
                ? 'Đang chờ sự kiện hội thoại từ local-server (:8766)'
                : 'Không có lượt nào khớp bộ lọc hiện tại'}
            </div>
            <div style={{ maxWidth: 340, fontSize: 12 }}>
              {allTurns.length === 0
                ? 'Bắt đầu một phiên họp trên Fluencieer hoặc mở tệp .jsonl ở mục Phát lại để kiểm tra chi tiết từng lượt.'
                : 'Thử chuyển về bộ lọc "Tất cả" để xem toàn bộ lịch sử lượt nói.'}
            </div>
          </div>
        ) : (
          filteredTurns.map((turn) => {
            const isSelected = turn.turn_id === selectedTurnId;
            const isMiss = Boolean(turn.adoption?.is_ai_miss);
            const hasDropped = Boolean(turn.branches?.slots?.some((s) => s.anti_repeat?.dropped));
            const isSilenceAbstained = Boolean(
              turn.silence_gate?.abstained ||
                turn.branches?.abstained ||
                turn.branches?.mode === 'SILENCE',
            );
            const lastStageChange =
              turn.stage_changes && turn.stage_changes.length > 0
                ? turn.stage_changes[turn.stage_changes.length - 1]
                : null;
            const milestones = buildTurnMilestones(turn);
            const turnDurationMs =
              turn.ended_ts_ms && turn.started_ts_ms && turn.ended_ts_ms > turn.started_ts_ms
                ? turn.ended_ts_ms - turn.started_ts_ms
                : undefined;

            return (
              <article
                key={turn.turn_id}
                className={`turn-card ${isSelected ? 'selected' : ''}`}
                onClick={() => setSelectedTurnId(turn.turn_id)}
              >
                {/* Turn Header Row */}
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                    marginBottom: 8,
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <strong className="mono" style={{ fontSize: 12.5 }}>
                      Lượt #{turn.turn_id}
                    </strong>
                    <span className="text-muted mono" style={{ fontSize: 11 }}>
                      {formatTime(turn.started_ts_ms)}
                      {turnDurationMs !== undefined ? ` · ${formatMs(turnDurationMs)}` : ''}
                    </span>
                    {turn.adoption && (
                      <span
                        className={isMiss ? 'text-red' : 'text-green'}
                        style={{ fontSize: 11.5, fontWeight: 500, display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        {isMiss ? (
                          <>
                            <span>AI gợi ý trượt</span>
                            <TermHint term="AI Miss" />
                          </>
                        ) : (
                          <span>
                            Bám nhánh #{turn.adoption.best_matched_branch_id ?? 1} (
                            {formatScore(turn.adoption.best_similarity)})
                          </span>
                        )}
                      </span>
                    )}
                    {lastStageChange && (
                      <span className="text-blue" style={{ fontSize: 11.5 }}>
                        · → {stageShortLabel(lastStageChange.stage)}
                      </span>
                    )}
                    {isSilenceAbstained && (
                      <span
                        className="text-amber"
                        style={{ fontSize: 11.5, display: 'inline-flex', alignItems: 'center', gap: 4 }}
                      >
                        <span>· Cổng im lặng (0 nhánh)</span>
                        <TermHint term="Silence Gate" />
                      </span>
                    )}
                    {hasDropped && (
                      <span className="text-muted" style={{ fontSize: 11.5 }}>
                        · Có nhánh loại lặp ý
                      </span>
                    )}
                  </div>

                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: 2 }}>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      title={turn.bookmarked ? 'Bỏ đánh dấu lượt này' : 'Đánh dấu lượt này'}
                      aria-label={`Đánh dấu lượt ${turn.turn_id}`}
                      onClick={(e) => {
                        e.stopPropagation();
                        toggleBookmark(turn.turn_id);
                      }}
                      style={{ color: turn.bookmarked ? 'var(--amber)' : undefined }}
                    >
                      <Bookmark size={12} fill={turn.bookmarked ? 'currentColor' : 'none'} />
                      <span>{turn.bookmarked ? 'Đã ghim' : 'Ghim'}</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn-ghost btn-sm"
                      title="Sao chép lời đã nói và 3 nhánh gợi ý"
                      onClick={(e) => handleCopySnapshot(e, turn.turn_id)}
                    >
                      {copiedTurnId === turn.turn_id ? (
                        <>
                          <Check size={12} className="text-green" />
                          <span className="text-green">Đã chép</span>
                        </>
                      ) : (
                        <>
                          <Copy size={12} />
                          <span>Snapshot</span>
                        </>
                      )}
                    </button>
                  </div>
                </div>

                {/* Intra-turn Segment Milestone Timeline Row */}
                {milestones.length > 0 && (
                  <div className="turn-milestone-strip" aria-label="Các mốc thời gian trong lượt">
                    {milestones.map((m, idx) => (
                      <React.Fragment key={m.key}>
                        {idx > 0 && <span className="turn-milestone-sep">→</span>}
                        <span className={`turn-milestone-chip tone-${m.tone}`}>
                          {m.deltaMs !== undefined && m.deltaMs > 0 && (
                            <span className="mono turn-milestone-delta">+{formatMs(m.deltaMs)}</span>
                          )}
                          <span>{m.label}</span>
                          {m.detail && <span className="mono turn-milestone-detail">({m.detail})</span>}
                        </span>
                      </React.Fragment>
                    ))}
                  </div>
                )}

                {/* Partner Speech + Translation (clean flat indentation, no inner card box) */}
                {turn.partner_text_en && (
                  <div style={{ marginBottom: 8, paddingLeft: 10, borderLeft: '1px solid var(--border-strong)' }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: 11,
                        color: 'var(--text-muted)',
                        marginBottom: 2,
                      }}
                    >
                      <span>
                        {turn.partner_speaker || 'Đối phương'}
                        {turn.partner_is_backchannel ? ' · tiếng đệm' : ''}
                      </span>
                      {turn.partner_translation_engine && (
                        <span className="mono">
                          Dịch: {turn.partner_translation_engine} · {formatMs(turn.partner_translation_ms)}
                        </span>
                      )}
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--text-primary)' }}>{turn.partner_text_en}</div>
                    {turn.partner_text_vi && (
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
                        {turn.partner_text_vi}
                      </div>
                    )}
                  </div>
                )}

                {/* User Spoken */}
                {(turn.user_clean_text || turn.user_raw_text) && (
                  <div style={{ marginBottom: 8 }}>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginBottom: 2 }}>
                      Lời bạn ({turn.user_is_interim ? 'nhận dạng tạm' : 'đã chốt'})
                      {turn.user_stripped_fillers && turn.user_stripped_fillers.length > 0 && (
                        <span> · Lọc từ đệm: {turn.user_stripped_fillers.join(', ')}</span>
                      )}
                    </div>
                    <div style={{ fontSize: 12.5, color: 'var(--text-primary)' }}>
                      {turn.user_clean_text || turn.user_raw_text}
                    </div>
                  </div>
                )}

                {/* Pure Silence Gate Abstention Row */}
                {isSilenceAbstained && (!turn.branches || turn.branches.slots.length === 0) && (
                  <div
                    className="branch-line"
                    style={{ borderColor: 'var(--amber-border)', marginTop: 6 }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <span className="text-amber" style={{ fontWeight: 500, marginRight: 6 }}>
                        Cổng im lặng (0 nhánh):
                      </span>
                      <span className="text-secondary">
                        {turn.silence_gate?.reason || 'Ngoài phạm vi tài liệu — chủ động không bịa gợi ý'}
                      </span>
                    </div>
                    {turn.silence_gate && (
                      <span className="mono text-muted" style={{ fontSize: 11, flexShrink: 0 }}>
                        cos {formatScore(turn.silence_gate.top_cosine)} · bm25 {formatScore(turn.silence_gate.top_bm25)}
                      </span>
                    )}
                  </div>
                )}

                {/* Locked Branches Summary (all locks in this turn) */}
                {(() => {
                  const locks =
                    turn.locked_branches && turn.locked_branches.length > 0
                      ? turn.locked_branches
                      : turn.locked_branch
                        ? [turn.locked_branch]
                        : [];
                  if (locks.length === 0) return null;
                  return (
                    <div className="lock-event-row" style={{ marginTop: 4, marginBottom: 6 }}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          gap: 8,
                          fontSize: 11,
                          color: 'var(--blue)',
                          fontWeight: 600,
                        }}
                      >
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <span>Đã chọn nhánh ({locks.length} lần)</span>
                          <TermHint term="Voice Lock" />
                        </span>
                        <span className="mono" style={{ fontWeight: 400 }}>
                          {locks.map((l) => `#${l.branch_id}`).join(' → ')}
                        </span>
                      </div>
                      {locks.map((l, idx) => (
                        <div
                          key={`${l.ts_ms ?? idx}-${idx}`}
                          style={{ fontSize: 11.5, color: 'var(--text-primary)', lineHeight: 1.4 }}
                        >
                          <span className="mono text-blue" style={{ marginRight: 5 }}>
                            #{l.branch_id}
                            {l.source ? ` (${l.source})` : ''}:
                          </span>
                          <span>{l.text || '—'}</span>
                        </div>
                      ))}
                    </div>
                  );
                })()}

                {/* 3 Generated Branches Summary */}
                {turn.branches && turn.branches.slots.length > 0 && (
                  <div style={{ marginTop: 6 }}>
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        fontSize: 11,
                        color: 'var(--text-muted)',
                        marginBottom: 4,
                      }}
                    >
                      <span>
                        Nhánh gợi ý (
                        {turn.branches.kind === 'proactive'
                          ? 'chủ động'
                          : turn.branches.kind === 'chained' || turn.branches.request_id?.startsWith('chain-')
                            ? 'nối tiếp sau Lock'
                            : 'ngập ngừng'}
                        {turn.branches_runs && turn.branches_runs.length > 1
                          ? ` · lần ${turn.branches_runs.length}/${turn.branches_runs.length}`
                          : ''}
                        )
                      </span>
                      <span className="mono">
                        E2E {formatMs(turn.branches.waterfall?.total_e2e_ms ?? turn.branches.total_ms)}
                      </span>
                    </div>
                    {turn.branches.spoken_prefix !== undefined && (
                      <div className="prefix-box" style={{ marginTop: 2, marginBottom: 6 }}>
                        <div className="prefix-box-label">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                            <TermHint term="Prefix" label="Prefix gửi vào AI" />
                          </span>
                          <span className="mono">
                            {turn.branches.spoken_prefix.trim()
                              ? `${turn.branches.spoken_prefix.trim().split(/\s+/).length} từ`
                              : '0 từ'}
                          </span>
                        </div>
                        <div style={{ fontSize: 11.5 }}>
                          {turn.branches.spoken_prefix.trim() ? (
                            `"${turn.branches.spoken_prefix}"`
                          ) : (
                            <span className="text-muted">(rỗng — mở lời mới)</span>
                          )}
                        </div>
                      </div>
                    )}
                    {turn.branches.slots.map((slot) => {
                      const effectiveBranchId =
                        slot.branch_id !== undefined ? slot.branch_id : slot.slot_id + 1;
                      const isMatched =
                        !isMiss &&
                        effectiveBranchId !== null &&
                        turn.adoption?.best_matched_branch_id === effectiveBranchId;
                      const isLocked =
                        effectiveBranchId !== null &&
                        turn.locked_branch?.branch_id === effectiveBranchId;
                      const isDropped = Boolean(slot.anti_repeat?.dropped);

                      return (
                        <div
                          key={slot.slot_id}
                          className={`branch-line ${
                            isDropped
                              ? 'branch-dropped'
                              : isMatched
                                ? 'branch-matched'
                                : isLocked
                                  ? 'branch-locked'
                                  : ''
                          }`}
                        >
                          <div style={{ minWidth: 0 }}>
                            <span className="text-secondary" style={{ fontWeight: 500, marginRight: 6 }}>
                              #{effectiveBranchId ?? slot.slot_id + 1} {slot.intent_label || `Slot ${slot.slot_id}`}:
                            </span>
                            <span style={{ color: 'var(--text-primary)' }}>
                              {slot.clean_text || slot.raw_llm_output || '—'}
                            </span>
                          </div>
                          <span
                            className={`mono ${
                              isDropped
                                ? 'text-amber'
                                : isMatched
                                  ? 'text-green'
                                  : isLocked
                                    ? 'text-blue'
                                    : 'text-muted'
                            }`}
                            style={{ fontSize: 11, flexShrink: 0 }}
                          >
                            {isDropped
                              ? 'Bị loại'
                              : isMatched
                                ? 'Khớp'
                                : isLocked
                                  ? 'Đã chọn'
                                  : formatMs(slot.llama_timings?.ttft_ms)}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}

                {turn.bookmark_note && (
                  <div style={{ marginTop: 7, fontSize: 11.5, color: 'var(--text-secondary)' }}>
                    Ghi chú: {turn.bookmark_note}
                  </div>
                )}
              </article>
            );
          })
        )}
      </div>
    </section>
  );
};
