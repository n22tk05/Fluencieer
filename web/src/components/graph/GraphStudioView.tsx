import React, { useMemo, useState } from 'react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatMs, normalizeFact } from '../../utils/format';
import { StatusDot } from '../common/StatusDot';
import { TermHint } from '../common/TermHint';
import { InteractiveGraph } from './InteractiveGraph';
import { SanitizationDiff } from './SanitizationDiff';
import { ExternalApiFunnel } from './ExternalApiFunnel';

type GraphSubView = 'interactive' | 'diff' | 'funnel';

export const GraphStudioView: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const [subView, setSubView] = useState<GraphSubView>('interactive');

  const graph = data.graph;
  const fallbackWarning =
    data.sanitizationReport?.fallback_warning ?? graph?.sanitization_report?.fallback_warning ?? null;

  const liveCounts = useMemo(() => {
    let gap = 0;
    let override = 0;
    let finalCount = 0;
    for (const n of graph?.nodes ?? []) {
      const nc = (n.change || '').toLowerCase();
      if (nc === 'gap') gap += 1;
      else if (nc === 'override') override += 1;
      else if (nc === 'final') finalCount += 1;
      else {
        for (const rawF of n.facts || []) {
          const fc = (normalizeFact(rawF).change || '').toLowerCase();
          if (fc === 'gap') {
            gap += 1;
            break;
          }
          if (fc === 'override') {
            override += 1;
            break;
          }
          if (fc === 'final') {
            finalCount += 1;
            break;
          }
        }
      }
    }
    return { gap, override, finalCount };
  }, [graph?.nodes]);

  return (
    <div className="graph-studio-layout">
      {/* Compact View Switcher & Metadata Strip */}
      <div className="compact-strip">
        <div className="seg-group" role="tablist" aria-label="Chế độ xem Graph Studio">
          <button
            type="button"
            role="tab"
            aria-selected={subView === 'interactive'}
            className={`seg-btn ${subView === 'interactive' ? 'active' : ''}`}
            onClick={() => setSubView('interactive')}
          >
            Đồ thị tương tác
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subView === 'diff'}
            className={`seg-btn ${subView === 'diff' ? 'active' : ''}`}
            onClick={() => setSubView('diff')}
          >
            So sánh Gemini Raw ↔ Đã lọc
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={subView === 'funnel'}
            className={`seg-btn ${subView === 'funnel' ? 'active' : ''}`}
            onClick={() => setSubView('funnel')}
          >
            Lịch sử gọi Gemini & Phễu GitHub ({data.geminiCalls.length})
          </button>
        </div>

        <div className="compact-kv-group">
          <div className="kv-item">
            <span>Nguồn dựng:</span>
            <strong>{graph?.builder || '—'}</strong>
          </div>
          <div className="kv-item">
            <TermHint term="Graph Delta" label="Delta Live:" />
            <strong className="mono">{data.graphDeltas.length}</strong>
          </div>
          {(liveCounts.gap > 0 || liveCounts.override > 0 || liveCounts.finalCount > 0) && (
            <div className="kv-item mono">
              <span className="text-amber">gap {liveCounts.gap}</span>
              <span>·</span>
              <span className="text-blue">override {liveCounts.override}</span>
              <span>·</span>
              <span className="text-green">final {liveCounts.finalCount}</span>
            </div>
          )}
          <div className="kv-item">
            <span>Dựng:</span>
            <strong className="mono">{formatMs(graph?.build_ms)}</strong>
          </div>
          <div className="kv-item">
            <TermHint term="Cosine" label="Embedding:" />
            <strong className="mono">
              {graph?.embed_backend || '—'} ({formatMs(graph?.embed_ms)})
            </strong>
          </div>
        </div>
      </div>

      {fallbackWarning === 'vietnamese_fallback' && (
        <div
          role="status"
          style={{
            flex: '0 0 auto',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            padding: '5px 2px 8px',
            marginBottom: 8,
            borderBottom: '1px solid var(--amber-border)',
            fontSize: 12,
            color: 'var(--amber)',
          }}
        >
          <StatusDot tone="amber" />
          <span>
            Cảnh báo fallback tiếng Việt: Gemini không phản hồi nên đồ thị đang dùng bộ phân tích cục bộ (nên bật Gemini để trích xuất & chuẩn hóa tiếng Anh đầy đủ).
          </span>
        </div>
      )}

      {subView === 'interactive' && <InteractiveGraph />}
      {subView === 'diff' && <SanitizationDiff />}
      {subView === 'funnel' && <ExternalApiFunnel />}
    </div>
  );
};
