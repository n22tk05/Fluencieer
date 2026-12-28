import React, { useMemo } from 'react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatMs } from '../../utils/format';
import { TermHint } from '../common/TermHint';
import { SegmentTimelineStrip } from './SegmentTimelineStrip';
import { TurnTimeline } from './TurnTimeline';
import { TurnDeepDive } from './TurnDeepDive';

export const LiveXRayView: React.FC = () => {
  const data = useInspectorStore((s) => s.data);

  const summary = useMemo(() => {
    const turns = data.turnOrder.map((id) => data.turnsById[id]).filter(Boolean);
    const totalTurns = turns.length;
    const misses = turns.filter((t) => t.adoption?.is_ai_miss).length;
    const silences = turns.filter(
      (t) => t.silence_gate?.abstained || t.branches?.abstained || t.branches?.mode === 'SILENCE',
    ).length;
    const bookmarked = turns.filter((t) => t.bookmarked).length;
    const e2es = turns
      .map((t) => t.branches?.waterfall?.total_e2e_ms ?? t.branches?.total_ms)
      .filter((v): v is number => typeof v === 'number');
    const avgE2e = e2es.length > 0 ? e2es.reduce((a, b) => a + b, 0) / e2es.length : null;
    const factsCoveredTotal = turns.reduce((acc, t) => acc + t.facts_covered.length, 0);
    return { totalTurns, misses, silences, bookmarked, avgE2e, factsCoveredTotal };
  }, [data.turnOrder, data.turnsById]);

  return (
    <div className="live-xray-layout">
      {/* Slim Summary Strip — compact supporting telemetry while Timeline + Deep-Dive take ~90% viewport */}
      <div className="compact-strip">
        <div className="compact-kv-group">
          <div className="kv-item">
            <span>Phiên:</span>
            <strong className="mono">{data.sessionMeta?.session_id || 'Chưa khởi tạo'}</strong>
          </div>
          <div className="kv-item">
            <span>Mô hình:</span>
            <strong className="mono">{data.sessionMeta?.qwen_model || '—'}</strong>
          </div>
          <div className="kv-item">
            <span>Tổng lượt:</span>
            <strong className="mono">{summary.totalTurns}</strong>
          </div>
          <div className="kv-item">
            <TermHint term="AI Miss" label="Gợi ý trượt:" />
            <strong className={`mono ${summary.misses > 0 ? 'text-red' : 'text-green'}`}>
              {summary.misses}
            </strong>
          </div>
          <div className="kv-item">
            <TermHint term="Silence Gate" label="Im lặng:" />
            <strong className={`mono ${summary.silences > 0 ? 'text-amber' : 'text-secondary'}`}>
              {summary.silences}
            </strong>
          </div>
          <div className="kv-item">
            <TermHint term="E2E" label="E2E TB:" />
            <strong className="mono">{formatMs(summary.avgE2e)}</strong>
          </div>
          <div className="kv-item">
            <span>Ý chính đã phủ:</span>
            <strong className="mono text-green">{summary.factsCoveredTotal}</strong>
          </div>
          <div className="kv-item">
            <span>Đã ghim:</span>
            <strong className="mono text-amber">{summary.bookmarked}</strong>
          </div>
        </div>
        <div className="kv-item mono text-muted">
          Sự kiện đã nhận: {data.totalEventsCount}
        </div>
      </div>

      {/* Horizontal Segment Timeline Row across all segments/turns */}
      <SegmentTimelineStrip />

      {/* Primary Hierarchy-First 2-Column Bento (42% Timeline / 58% Deep-Dive) */}
      <div className="live-xray-grid">
        <TurnTimeline />
        <TurnDeepDive />
      </div>
    </div>
  );
};
