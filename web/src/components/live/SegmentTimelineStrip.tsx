import React, { useEffect, useMemo, useRef } from 'react';
import { useInspectorStore } from '../../store/useInspectorStore';
import type { TurnAggregate } from '../../types/inspector';
import { formatMs, formatTime } from '../../utils/format';

export type MilestoneTone = 'blue' | 'green' | 'amber' | 'red' | 'muted';

export interface TurnMilestone {
  key: string;
  tsMs?: number;
  deltaMs?: number;
  label: string;
  detail?: string;
  tone: MilestoneTone;
}

function formatOffsetSec(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '+0.0s';
  const totalSec = ms / 1000;
  if (totalSec < 60) {
    return `+${totalSec.toFixed(1)}s`;
  }
  const mins = Math.floor(totalSec / 60);
  const remSec = (totalSec % 60).toFixed(1).padStart(4, '0');
  return `+${mins}:${remSec}s`;
}

export function buildTurnMilestones(turn: TurnAggregate): TurnMilestone[] {
  const baseTs = turn.started_ts_ms;
  const delta = (ts?: number) =>
    typeof ts === 'number' && typeof baseTs === 'number' && ts >= baseTs ? ts - baseTs : undefined;

  // Prefer exact chronological reconstruction from raw_events when available
  if (turn.raw_events && turn.raw_events.length > 0) {
    const items: TurnMilestone[] = [];
    let sawFirstSpeech = false;

    for (const evt of turn.raw_events) {
      const p = (evt.payload ?? {}) as Record<string, unknown>;
      switch (evt.type) {
        case 'stt.partner_final': {
          const isBc = Boolean(p.is_backchannel);
          items.push({
            key: `ev-${evt.seq}`,
            tsMs: evt.ts_ms,
            deltaMs: delta(evt.ts_ms),
            label: isBc ? 'Đối phương (đệm)' : 'Đối phương',
            detail: typeof p.speech_ms === 'number' && p.speech_ms > 0 ? formatMs(p.speech_ms) : undefined,
            tone: 'muted',
          });
          break;
        }
        case 'stt.translation': {
          items.push({
            key: `ev-${evt.seq}`,
            tsMs: evt.ts_ms,
            deltaMs: delta(evt.ts_ms),
            label: 'Dịch VI',
            detail: typeof p.latency_ms === 'number' ? formatMs(p.latency_ms) : undefined,
            tone: 'muted',
          });
          break;
        }
        case 'turn.transition': {
          const toState = String(p.to_state || '');
          const fromState = String(p.from_state || '');
          if (toState === 'SPEAKING' && !sawFirstSpeech) {
            sawFirstSpeech = true;
            items.push({
              key: `ev-${evt.seq}`,
              tsMs: evt.ts_ms,
              deltaMs: delta(evt.ts_ms),
              label: 'Bắt đầu nói',
              tone: 'green',
            });
          } else if (toState === 'THINKING_PAUSE' && fromState === 'SPEAKING') {
            items.push({
              key: `ev-${evt.seq}`,
              tsMs: evt.ts_ms,
              deltaMs: delta(evt.ts_ms),
              label: 'Ngừng nói',
              detail: typeof p.silence_ms === 'number' ? formatMs(p.silence_ms) : undefined,
              tone: 'amber',
            });
          } else if (toState === 'TURN_END') {
            items.push({
              key: `ev-${evt.seq}`,
              tsMs: evt.ts_ms,
              deltaMs: delta(evt.ts_ms),
              label: 'Kết lượt',
              detail: typeof p.silence_ms === 'number' ? formatMs(p.silence_ms) : undefined,
              tone: 'muted',
            });
          }
          break;
        }
        case 'stt.user_interim': {
          if (!sawFirstSpeech) {
            sawFirstSpeech = true;
            items.push({
              key: `ev-${evt.seq}`,
              tsMs: evt.ts_ms,
              deltaMs: delta(evt.ts_ms),
              label: 'Bắt đầu nói',
              tone: 'green',
            });
          }
          break;
        }
        case 'branch.locked': {
          const bid = Number(p.branch_id ?? 1);
          const src = String(p.source || '');
          const isVoice = src.includes('voice');
          items.push({
            key: `ev-${evt.seq}`,
            tsMs: evt.ts_ms,
            deltaMs: delta(evt.ts_ms),
            label: isVoice ? `Voice Lock #${bid}` : `Chốt #${bid}`,
            tone: 'blue',
          });
          break;
        }
        case 'branches.generated': {
          const reqId = String(p.request_id || '');
          const kind = String(p.kind || '');
          const isChained = kind === 'chained' || reqId.startsWith('chain-');
          const isProactive = kind === 'proactive' || reqId.startsWith('proactive-');
          const abstained = Boolean(p.abstained) || String(p.mode || '') === 'SILENCE';
          const slots = Array.isArray(p.slots) ? p.slots : [];
          const activeCount = slots.filter(
            (s) => !(s && typeof s === 'object' && (s as { anti_repeat?: { dropped?: boolean } }).anti_repeat?.dropped),
          ).length;
          const totalMs =
            (p.waterfall as { total_e2e_ms?: number } | undefined)?.total_e2e_ms ??
            (typeof p.total_ms === 'number' ? p.total_ms : undefined);

          items.push({
            key: `ev-${evt.seq}`,
            tsMs: evt.ts_ms,
            deltaMs: delta(evt.ts_ms),
            label: abstained
              ? 'Cổng im lặng (0)'
              : isChained
                ? `Nhánh nối tiếp (${activeCount})`
                : isProactive
                  ? `Gợi ý mở lời (${activeCount})`
                  : `Sinh nhánh (${activeCount})`,
            detail: totalMs !== undefined ? formatMs(totalMs) : undefined,
            tone: abstained ? 'amber' : isChained ? 'blue' : 'green',
          });
          break;
        }
        case 'stt.user_final': {
          items.push({
            key: `ev-${evt.seq}`,
            tsMs: evt.ts_ms,
            deltaMs: delta(evt.ts_ms),
            label: 'Chốt STT',
            detail: typeof p.word_count === 'number' ? `${p.word_count} từ` : undefined,
            tone: 'green',
          });
          break;
        }
        case 'branch.adoption': {
          if (Boolean(p.is_ai_miss)) {
            items.push({
              key: `ev-${evt.seq}`,
              tsMs: evt.ts_ms,
              deltaMs: delta(evt.ts_ms),
              label: 'AI trượt',
              tone: 'red',
            });
          }
          break;
        }
        default:
          break;
      }
    }
    if (items.length > 0) {
      return items;
    }
  }

  // Fallback synthesis when hydrated without raw_events
  const fallback: TurnMilestone[] = [];
  if (turn.partner_text_en) {
    fallback.push({
      key: 'partner',
      tsMs: baseTs,
      deltaMs: 0,
      label: 'Đối phương',
      detail: turn.partner_speech_ms ? formatMs(turn.partner_speech_ms) : undefined,
      tone: 'muted',
    });
  }
  if (turn.user_clean_text || turn.user_raw_text) {
    fallback.push({
      key: 'user',
      tsMs: baseTs,
      deltaMs: 0,
      label: 'Bạn nói',
      detail: turn.user_speech_ms ? formatMs(turn.user_speech_ms) : undefined,
      tone: 'green',
    });
  }
  for (const [idx, lb] of (turn.locked_branches || (turn.locked_branch ? [turn.locked_branch] : [])).entries()) {
    const isVoice = (lb.source || '').includes('voice');
    fallback.push({
      key: `lock-${idx}`,
      tsMs: lb.ts_ms,
      deltaMs: delta(lb.ts_ms),
      label: isVoice ? `Voice Lock #${lb.branch_id}` : `Chốt #${lb.branch_id}`,
      tone: 'blue',
    });
  }
  for (const [idx, br] of (turn.branches_runs || (turn.branches ? [turn.branches] : [])).entries()) {
    const isChained = br.kind === 'chained' || Boolean(br.request_id?.startsWith('chain-'));
    const isProactive = br.kind === 'proactive';
    const e2e = br.waterfall?.total_e2e_ms ?? br.total_ms;
    fallback.push({
      key: `br-${idx}`,
      tsMs: br.ts_ms,
      deltaMs: delta(br.ts_ms),
      label: br.abstained
        ? 'Cổng im lặng'
        : isChained
          ? 'Nhánh nối tiếp'
          : isProactive
            ? 'Gợi ý mở lời'
            : 'Sinh nhánh',
      detail: e2e !== undefined ? formatMs(e2e) : undefined,
      tone: br.abstained ? 'amber' : isChained ? 'blue' : 'green',
    });
  }
  return fallback;
}

interface DerivedSegmentItem {
  turnId: number;
  startMs: number;
  endMs: number;
  durationMs: number;
  offsetFromSessionMs: number;
  gapBeforeMs: number;
  tone: MilestoneTone;
  roleLabel: string;
  lockCount: number;
  chainedCount: number;
  branchRunCount: number;
  snippet: string;
  milestones: TurnMilestone[];
}

export const SegmentTimelineStrip: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const selectedTurnId = useInspectorStore((s) => s.selectedTurnId);
  const setSelectedTurnId = useInspectorStore((s) => s.setSelectedTurnId);
  const followLive = useInspectorStore((s) => s.followLive);

  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const selectedPillRef = useRef<HTMLButtonElement | null>(null);

  const timeline = useMemo(() => {
    const turns = data.turnOrder
      .map((id) => data.turnsById[id])
      .filter((t): t is TurnAggregate => Boolean(t));

    if (turns.length === 0) {
      return { segments: [] as DerivedSegmentItem[], sessionStartMs: 0, totalSpanMs: 0 };
    }

    const firstTurnTs = turns.find((t) => typeof t.started_ts_ms === 'number' && t.started_ts_ms > 0)?.started_ts_ms ?? 0;
    const metaStart =
      typeof data.sessionMeta?.started_at === 'number' && data.sessionMeta.started_at > 0
        ? data.sessionMeta.started_at
        : firstTurnTs;
    const sessionStartMs = firstTurnTs > 0 ? Math.min(firstTurnTs, metaStart || firstTurnTs) : 0;

    const segments: DerivedSegmentItem[] = [];
    let prevEndMs = 0;

    for (const turn of turns) {
      const startMs = turn.started_ts_ms ?? (prevEndMs > 0 ? prevEndMs : sessionStartMs);
      const fallbackDur =
        turn.user_speech_ms ??
        turn.partner_speech_ms ??
        turn.branches?.waterfall?.total_e2e_ms ??
        turn.branches?.total_ms ??
        800;
      const rawEnd = turn.ended_ts_ms && turn.ended_ts_ms > startMs ? turn.ended_ts_ms : startMs + fallbackDur;
      const endMs = Math.max(startMs + 300, rawEnd);
      const durationMs = Math.max(0, rawEnd - startMs);
      const gapBeforeMs = prevEndMs > 0 && startMs > prevEndMs ? startMs - prevEndMs : 0;
      prevEndMs = Math.max(prevEndMs, endMs);

      const locks = turn.locked_branches?.length
        ? turn.locked_branches
        : turn.locked_branch
          ? [turn.locked_branch]
          : [];
      const runs = turn.branches_runs?.length
        ? turn.branches_runs
        : turn.branches
          ? [turn.branches]
          : [];
      const chainedCount = runs.filter(
        (r) => r.kind === 'chained' || Boolean(r.request_id?.startsWith('chain-')),
      ).length;

      const isMiss = Boolean(turn.adoption?.is_ai_miss);
      const isSilence = Boolean(
        turn.silence_gate?.abstained ||
          turn.branches?.abstained ||
          turn.branches?.mode === 'SILENCE',
      );
      const hasUser = Boolean(turn.user_clean_text || turn.user_raw_text);
      const hasPartner = Boolean(turn.partner_text_en);

      let tone: MilestoneTone = 'muted';
      if (isMiss) tone = 'red';
      else if (isSilence) tone = 'amber';
      else if (locks.length > 0 || chainedCount > 0) tone = 'blue';
      else if (hasUser) tone = 'green';

      const roleLabel =
        hasPartner && hasUser
          ? 'Đôi bên'
          : hasPartner
            ? turn.partner_is_backchannel
              ? 'Đệm'
              : 'Đối phương'
            : hasUser
              ? 'Bạn nói'
              : 'Hệ thống';

      const rawText = (turn.user_clean_text || turn.user_raw_text || turn.partner_text_en || '').trim();
      const snippet = rawText.length > 42 ? `${rawText.slice(0, 42)}…` : rawText || 'Đang xử lý...';

      segments.push({
        turnId: turn.turn_id,
        startMs,
        endMs,
        durationMs,
        offsetFromSessionMs: sessionStartMs > 0 && startMs >= sessionStartMs ? startMs - sessionStartMs : 0,
        gapBeforeMs,
        tone,
        roleLabel,
        lockCount: locks.length,
        chainedCount,
        branchRunCount: runs.length,
        snippet,
        milestones: buildTurnMilestones(turn),
      });
    }

    const minStart = segments[0]?.startMs ?? 0;
    const maxEnd = segments[segments.length - 1]?.endMs ?? minStart + 1000;
    const totalSpanMs = Math.max(1000, maxEnd - minStart);

    return { segments, sessionStartMs: minStart, totalSpanMs };
  }, [data.turnOrder, data.turnsById, data.sessionMeta]);

  useEffect(() => {
    if (selectedPillRef.current) {
      selectedPillRef.current.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
        inline: 'nearest',
      });
    } else if (followLive && scrollContainerRef.current) {
      scrollContainerRef.current.scrollLeft = scrollContainerRef.current.scrollWidth;
    }
  }, [selectedTurnId, timeline.segments.length, followLive]);

  if (timeline.segments.length === 0) {
    return (
      <div className="segment-timeline-bar empty" aria-label="Timeline các đoạn hội thoại">
        <span className="segment-timeline-label">Timeline các đoạn:</span>
        <span className="text-muted" style={{ fontSize: 11.5 }}>
          Chưa có đoạn hội thoại nào — timeline từng đoạn, thời điểm chốt Voice Lock & nhánh nối tiếp sẽ hiển thị tại đây.
        </span>
      </div>
    );
  }

  return (
    <section className="segment-timeline-bar" aria-label="Timeline các đoạn hội thoại">
      {/* Proportional Time Axis Bar across the whole session */}
      <div className="segment-axis-row">
        <span className="segment-timeline-label">
          Timeline đoạn ({timeline.segments.length})
        </span>
        <div className="segment-axis-track" role="list" aria-label="Trục tỷ lệ thời gian các đoạn">
          {timeline.segments.map((seg) => {
            const leftPct = Math.max(
              0,
              Math.min(99.2, ((seg.startMs - timeline.sessionStartMs) / timeline.totalSpanMs) * 100),
            );
            const rawWidthPct = ((seg.endMs - seg.startMs) / timeline.totalSpanMs) * 100;
            const widthPct = Math.max(1.2, Math.min(100 - leftPct, rawWidthPct));
            const isSelected = seg.turnId === selectedTurnId;

            return (
              <button
                key={seg.turnId}
                type="button"
                role="listitem"
                className={`segment-axis-block tone-${seg.tone} ${isSelected ? 'selected' : ''}`}
                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                onClick={() => setSelectedTurnId(seg.turnId)}
                title={`#${seg.turnId} (${formatTime(seg.startMs)}, kéo dài ${formatMs(seg.durationMs)}) — ${seg.roleLabel}: ${seg.snippet}`}
              />
            );
          })}
        </div>
        <span className="mono text-muted" style={{ fontSize: 11, flexShrink: 0 }}>
          Tổng {formatMs(timeline.totalSpanMs)}
        </span>
      </div>

      {/* Scrollable Segment Pills with Lock/Chained/Gap indicators */}
      <div className="segment-pills-scroll" ref={scrollContainerRef}>
        {timeline.segments.map((seg) => {
          const isSelected = seg.turnId === selectedTurnId;
          const showGapWarning = seg.gapBeforeMs >= 2500;

          return (
            <React.Fragment key={seg.turnId}>
              {showGapWarning && (
                <span
                  className="segment-gap-badge mono"
                  title={`Khoảng nghỉ / chờ giữa hai đoạn: ${formatMs(seg.gapBeforeMs)}`}
                >
                  +{formatMs(seg.gapBeforeMs)}
                </span>
              )}
              <button
                ref={isSelected ? selectedPillRef : null}
                type="button"
                className={`segment-pill tone-${seg.tone} ${isSelected ? 'selected' : ''}`}
                onClick={() => setSelectedTurnId(seg.turnId)}
                title={`Lượt #${seg.turnId} · ${formatTime(seg.startMs)} (${formatOffsetSec(seg.offsetFromSessionMs)}) · Thời lượng ${formatMs(seg.durationMs)}\n${seg.snippet}`}
              >
                <div className="segment-pill-top">
                  <strong className="mono">#{seg.turnId}</strong>
                  <span className="segment-role">{seg.roleLabel}</span>
                  <span className="mono text-muted">{formatOffsetSec(seg.offsetFromSessionMs)}</span>
                  {seg.durationMs > 0 && (
                    <span className="segment-dur mono">{formatMs(seg.durationMs)}</span>
                  )}
                  {seg.lockCount > 0 && (
                    <span className="segment-tag tag-blue mono">Lock×{seg.lockCount}</span>
                  )}
                  {seg.chainedCount > 0 && (
                    <span className="segment-tag tag-blue mono">Chained×{seg.chainedCount}</span>
                  )}
                  {seg.tone === 'red' && <span className="segment-tag tag-red">Trượt</span>}
                </div>
                <div className="segment-pill-snippet">{seg.snippet}</div>
              </button>
            </React.Fragment>
          );
        })}
      </div>
    </section>
  );
};
