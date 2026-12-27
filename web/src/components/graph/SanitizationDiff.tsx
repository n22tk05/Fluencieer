import React from 'react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { SectionHeader } from '../common/SectionHeader';
import { TermHint } from '../common/TermHint';

export const SanitizationDiff: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const report = data.sanitizationReport ?? data.graph?.sanitization_report;
  const graph = data.graph;

  const latestGraphCall = [...data.geminiCalls]
    .reverse()
    .find((c) => c.purpose === 'graph_build');

  if (!report && !graph) {
    return (
      <section className="bento-card" style={{ flex: 1 }}>
        <div className="empty-state">
          <div className="empty-state-title">Chưa có báo cáo đối chiếu Gemini Raw ↔ Đã lọc</div>
          <div style={{ fontSize: 12 }}>
            Dữ liệu sẽ xuất hiện sau khi KnowledgeGraphBuilder hoàn tất dựng đồ thị từ tài liệu chuẩn bị.
          </div>
        </div>
      </section>
    );
  }

  const rawJsonString = report?.gemini_raw_parsed
    ? JSON.stringify(report.gemini_raw_parsed, null, 2)
    : latestGraphCall?.raw_response_text || 'Không có bản JSON thô (dựng bằng local_fallback).';

  const sanitizedJsonString = graph
    ? JSON.stringify({ nodes: graph.nodes, edges: graph.edges }, null, 2)
    : '{}';

  const hotwordsAudit = report?.hotwords_audit;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12, flex: 1, minHeight: 0, overflow: 'auto' }}>
      {/* Summary Diff Strip */}
      <div className="compact-strip" style={{ marginBottom: 0 }}>
        <div className="compact-kv-group">
          <div className="kv-item">
            <TermHint term="Sanitized" label="Bộ dựng:" />
            <strong>{graph?.builder || '—'}</strong>
          </div>
          <div className="kv-item">
            <span>Nút giữ lại:</span>
            <strong className="mono">
              {report?.nodes_kept_count ?? graph?.nodes.length ?? 0}/{report?.nodes_raw_count ?? graph?.nodes.length ?? 0}
            </strong>
          </div>
          <div className="kv-item">
            <span>Cạnh giữ lại:</span>
            <strong className="mono">
              {report?.edges_kept_count ?? graph?.edges.length ?? 0}/{report?.edges_raw_count ?? graph?.edges.length ?? 0}
            </strong>
          </div>
          <div className="kv-item">
            <span>Cạnh bị loại:</span>
            <strong className={`mono ${(report?.edges_dropped?.length ?? 0) > 0 ? 'text-red' : 'text-green'}`}>
              {report?.edges_dropped?.length ?? 0}
            </strong>
          </div>
          <div className="kv-item">
            <span>Hotword ảo giác bị chặn:</span>
            <strong className={`mono ${(hotwordsAudit?.gemini_rejected?.length ?? 0) > 0 ? 'text-red' : 'text-green'}`}>
              {hotwordsAudit?.gemini_rejected?.length ?? 0}
            </strong>
          </div>
          <div className="kv-item">
            <span>Thuật ngữ Regex bổ sung:</span>
            <strong className="mono text-green">{hotwordsAudit?.regex_added?.length ?? 0}</strong>
          </div>
        </div>
      </div>

      {/* Explicit Audit Diff Rows */}
      <section className="bento-card" style={{ flex: '0 0 auto' }}>
        <SectionHeader title="Chi tiết các thay đổi trong bước làm sạch (Sanitization Audit)" termHint="Sanitized" />
        <div
          className="bento-card-body"
          style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 20 }}
        >
          {/* Column 1: Nodes & Edges changes */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 2 }}>Nút & Cạnh bị loại / đổi tên / chuẩn hóa</div>

            {(report?.nodes_dropped?.length ?? 0) > 0 &&
              report!.nodes_dropped!.map((nd, i) => (
                <div key={`nd-${i}`} className="diff-removed" style={{ fontSize: 12 }}>
                  <strong className="text-red">− Loại nút:</strong> {nd.title || nd.id || '(không tiêu đề)'} · Lý do:{' '}
                  <span className="mono">{nd.reason}</span>
                </div>
              ))}

            {(report?.edges_dropped?.length ?? 0) > 0 &&
              report!.edges_dropped!.map((ed, i) => (
                <div key={`ed-${i}`} className="diff-removed" style={{ fontSize: 12 }}>
                  <strong className="text-red">− Loại cạnh:</strong>{' '}
                  <span className="mono">
                    {ed.src} → {ed.dst} ({ed.rel})
                  </span>{' '}
                  · Lý do: <span className="mono">{ed.reason}</span>
                </div>
              ))}

            {(report?.node_ids_renamed?.length ?? 0) > 0 &&
              report!.node_ids_renamed!.map((rn, i) => (
                <div key={`rn-${i}`} className="diff-changed" style={{ fontSize: 12 }}>
                  <strong className="text-amber">~ Đổi ID nút:</strong>{' '}
                  <span className="mono">
                    {rn.old_id} → {rn.new_id}
                  </span>
                </div>
              ))}

            {(report?.edge_rels_coerced?.length ?? 0) > 0 &&
              report!.edge_rels_coerced!.map((rc, i) => (
                <div key={`rc-${i}`} className="diff-changed" style={{ fontSize: 12 }}>
                  <strong className="text-amber">~ Ép kiểu quan hệ:</strong>{' '}
                  <span className="mono">
                    {rc.src} → {rc.dst}: {rc.raw_rel} → {rc.new_rel}
                  </span>
                </div>
              ))}

            {(report?.facts_cleaned_diffs?.length ?? 0) > 0 &&
              report!.facts_cleaned_diffs!.map((fd, i) => (
                <div key={`fd-${i}`} className="diff-changed" style={{ fontSize: 12 }}>
                  <strong className="text-amber">~ Chuẩn hóa Fact ({fd.node_id}):</strong> "{fd.before}" → "{fd.after}"
                </div>
              ))}

            {(report?.nodes_dropped?.length ?? 0) === 0 &&
              (report?.edges_dropped?.length ?? 0) === 0 &&
              (report?.node_ids_renamed?.length ?? 0) === 0 &&
              (report?.edge_rels_coerced?.length ?? 0) === 0 && (
                <div className="text-muted" style={{ fontSize: 12 }}>Không có nút hay cạnh nào bị sửa đổi.</div>
              )}
          </div>

          {/* Column 2: Hotwords Audit */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6, borderLeft: '1px solid var(--border)', paddingLeft: 18 }}>
            <div style={{ fontWeight: 600, fontSize: 12, marginBottom: 2 }}>Kiểm duyệt Hotwords (Chống ảo giác & Bổ sung Regex)</div>
            {(hotwordsAudit?.gemini_rejected?.length ?? 0) > 0 &&
              hotwordsAudit!.gemini_rejected!.map((rej, i) => (
                <div key={`rej-${i}`} className="diff-removed" style={{ fontSize: 12 }}>
                  <strong className="text-red">− Chặn từ khóa:</strong>{' '}
                  <span className="mono">{rej.term}</span> · Lý do: <span className="mono">{rej.reason}</span>
                </div>
              ))}

            {(hotwordsAudit?.regex_added?.length ?? 0) > 0 && (
              <div className="diff-added" style={{ fontSize: 12 }}>
                <strong className="text-green">+ Regex bổ sung ({hotwordsAudit!.regex_added!.length}):</strong>{' '}
                <span className="mono">{hotwordsAudit!.regex_added!.join(', ')}</span>
              </div>
            )}

            {(hotwordsAudit?.gemini_accepted?.length ?? 0) > 0 && (
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', padding: '3px 0' }}>
                <strong>Đã chấp nhận từ Gemini ({hotwordsAudit!.gemini_accepted!.length}):</strong>{' '}
                <span className="mono text-primary">{hotwordsAudit!.gemini_accepted!.join(', ')}</span>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* Side-by-Side Raw vs Sanitized JSON */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, flex: 1, minHeight: 280 }}>
        <section className="bento-card">
          <SectionHeader title="JSON thô từ Gemini (Trước làm sạch)" />
          <div className="bento-card-body">
            <pre className="code-block">{rawJsonString}</pre>
          </div>
        </section>

        <section className="bento-card">
          <SectionHeader title="Đồ thị đã làm sạch (Sau kiểm duyệt)" />
          <div className="bento-card-body">
            <pre className="code-block">{sanitizedJsonString}</pre>
          </div>
        </section>
      </div>
    </div>
  );
};
