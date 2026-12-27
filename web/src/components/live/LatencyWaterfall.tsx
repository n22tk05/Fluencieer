import React from 'react';
import type { WaterfallTimings } from '../../types/inspector';
import { formatMs } from '../../utils/format';
import { TermHint } from '../common/TermHint';

interface LatencyWaterfallProps {
  waterfall?: WaterfallTimings;
}

export const LatencyWaterfall: React.FC<LatencyWaterfallProps> = ({ waterfall }) => {
  if (!waterfall) {
    return <div className="text-muted">Chưa có dữ liệu thác độ trễ cho lượt này.</div>;
  }

  const segments = [
    { key: 'silence', label: 'Chờ im lặng', ms: waterfall.silence_wait_ms ?? 0, color: '#52525e' },
    { key: 'retrieval', label: 'Truy xuất 1-hop', ms: waterfall.retrieval_ms ?? 0, color: '#7aa2f7' },
    { key: 'prefill', label: 'Prefill', ms: waterfall.prefill_ms ?? 0, color: '#d9a05b' },
    { key: 'decode', label: 'Decode GPU', ms: waterfall.decode_ms ?? 0, color: '#5fb878' },
    { key: 'gloss', label: 'GlossTrie', ms: waterfall.gloss_ms ?? 0, color: '#8a8a98' },
  ];

  const sum = segments.reduce((acc, s) => acc + Math.max(0, s.ms), 0);
  const total = Math.max(waterfall.total_e2e_ms ?? sum, sum, 1);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12 }}>
        <span className="text-primary" style={{ fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 5 }}>
          <TermHint term="Waterfall" label="Thác độ trễ xử lý" />
        </span>
        <span className="mono text-secondary">
          <TermHint term="E2E" label="Tổng E2E:" />{' '}
          <strong className={total > 1200 ? 'text-amber' : 'text-green'}>
            {formatMs(waterfall.total_e2e_ms ?? sum)}
          </strong>
        </span>
      </div>

      <div
        style={{
          display: 'flex',
          width: '100%',
          height: 12,
          background: 'var(--bg-inset)',
          border: '1px solid var(--border)',
          borderRadius: 3,
          overflow: 'hidden',
        }}
      >
        {segments.map((seg) => {
          if (seg.ms <= 0) return null;
          const pct = Math.max(1.5, (seg.ms / total) * 100);
          return (
            <div
              key={seg.key}
              title={`${seg.label}: ${formatMs(seg.ms)}`}
              style={{
                width: `${pct}%`,
                background: seg.color,
                borderRight: '1px solid var(--bg-page)',
                minWidth: 3,
              }}
            />
          );
        })}
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px 16px', fontSize: 11.5 }}>
        {segments.map((seg) => (
          <span
            key={seg.key}
            style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--text-secondary)' }}
          >
            <span style={{ width: 7, height: 7, borderRadius: 2, background: seg.color, display: 'inline-block' }} />
            <span>{seg.label}</span>
            <strong className="mono text-primary">{formatMs(seg.ms)}</strong>
          </span>
        ))}
      </div>
    </div>
  );
};
