import React from 'react';
import type { DigestUpdateRecord } from '../../types/inspector';
import { formatMs, formatTime } from '../../utils/format';

interface DigestDiffProps {
  records: DigestUpdateRecord[];
}

function computeLineDiff(beforeText: string, afterText: string) {
  const beforeLines = (beforeText || '').split(/\r?\n/).filter((l) => l.trim().length > 0);
  const afterLines = (afterText || '').split(/\r?\n/).filter((l) => l.trim().length > 0);
  const beforeSet = new Set(beforeLines);
  const afterSet = new Set(afterLines);

  const removed = beforeLines.filter((l) => !afterSet.has(l));
  const kept = afterLines.filter((l) => beforeSet.has(l));
  const added = afterLines.filter((l) => !beforeSet.has(l));

  return { removed, kept, added };
}

export const DigestDiff: React.FC<DigestDiffProps> = ({ records }) => {
  if (records.length === 0) {
    return (
      <div className="empty-state">
        <div className="empty-state-title">Chưa có bản cập nhật Running Digest nào</div>
        <div style={{ fontSize: 12 }}>
          Khi cửa sổ Recent Turns nén lượt cũ, thay đổi Trước → Sau của Running Digest sẽ hiện tại đây.
        </div>
      </div>
    );
  }

  return (
    <div>
      {[...records].reverse().map((rec, idx) => {
        const { removed, kept, added } = computeLineDiff(rec.previous_digest, rec.new_digest);
        return (
          <article key={idx} className="flat-section">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 8,
                marginBottom: 8,
                fontSize: 11.5,
                color: 'var(--text-secondary)',
                flexWrap: 'wrap',
              }}
            >
              <div>
                <strong className="text-primary">
                  Nén tới lượt #{rec.compressed_until_idx ?? rec.turn_id ?? '?'}
                </strong>{' '}
                · Nguồn: <strong className="text-primary">{rec.source}</strong> · Độ trễ:{' '}
                <strong className="mono text-primary">{formatMs(rec.latency_ms)}</strong>
              </div>
              <div className="mono text-muted">
                {rec.applied_immediately ? 'Áp dụng ngay' : 'Xếp hàng chờ TURN_END'} · {formatTime(rec.ts_ms)}
              </div>
            </div>

            <div style={{ display: 'flex', flexDirection: 'column', gap: 3, fontSize: 12 }}>
              {removed.map((line, i) => (
                <div key={`r-${i}`} className="diff-removed">
                  <span className="mono text-red">− </span>
                  {line}
                </div>
              ))}
              {kept.map((line, i) => (
                <div key={`k-${i}`} style={{ padding: '2px 8px', color: 'var(--text-secondary)' }}>
                  <span className="mono text-muted">  </span>
                  {line}
                </div>
              ))}
              {added.map((line, i) => (
                <div key={`a-${i}`} className="diff-added">
                  <span className="mono text-green">+ </span>
                  {line}
                </div>
              ))}
            </div>
          </article>
        );
      })}
    </div>
  );
};
