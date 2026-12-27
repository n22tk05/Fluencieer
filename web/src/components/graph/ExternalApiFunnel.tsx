import React, { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatMs, formatTime, toFiniteNumber } from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';

export const ExternalApiFunnel: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const [expandedCallId, setExpandedCallId] = useState<string | null>(null);

  const gh = data.githubIngest;
  const prep = data.prepIngested;
  const calls = data.geminiCalls;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10, flex: 1, minHeight: 0, overflow: 'auto' }}>
      {/* GitHub & Preparation Ingestion Funnel */}
      <section className="bento-card" style={{ flex: '0 0 auto' }}>
        <SectionHeader
          title="Phễu nạp tài liệu & Kiểm tra giới hạn 16.000 ký tự"
          meta={
            gh?.repo ? <span className="mono">Kho mã: {gh.repo}</span> : <span>Nguồn: {prep?.source || 'chưa nạp'}</span>
          }
        />
        <div className="bento-card-body">
          {!gh && !prep ? (
            <div className="text-muted">Chưa có sự kiện nạp tài liệu chuẩn bị hoặc GitHub context.</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
              <div className="compact-kv-group">
                {gh && (
                  <>
                    <div className="kv-item">
                      <span>Issue / Bình luận:</span>
                      <strong className="mono">
                        {gh.issue_count ?? 0} issue · {gh.comment_count ?? 0} bình luận
                      </strong>
                    </div>
                    <div className="kv-item">
                      <span>Ký tự gốc → Sau lọc:</span>
                      <strong className="mono">
                        {(toFiniteNumber(gh.raw_chars_before_clean) ?? 0).toLocaleString()} → {(toFiniteNumber(gh.clean_chars) ?? 0).toLocaleString()}
                      </strong>
                    </div>
                    <div className="kv-item">
                      <span>Cắt khối mã:</span>
                      <strong className="mono">{gh.stripped_code_blocks_count ?? 0} khối</strong>
                    </div>
                    <div className="kv-item">
                      <span>Chạm trần 16.000 ký tự:</span>
                      <strong className={gh.truncated_at_16000 ? 'text-amber' : 'text-green'}>
                        {gh.truncated_at_16000 ? 'Có (đã cắt bớt)' : 'Không'}
                      </strong>
                    </div>
                    <div className="kv-item">
                      <span>Độ trễ tải GitHub:</span>
                      <strong className="mono">{formatMs(gh.latency_ms)}</strong>
                    </div>
                  </>
                )}
                {prep && (
                  <div className="kv-item">
                    <span>Gửi sang Gemini:</span>
                    <strong className="mono">
                      {(toFiniteNumber(prep.sent_to_gemini_chars) ?? 0).toLocaleString()} / {(toFiniteNumber(prep.total_chars) ?? 0).toLocaleString()} ký tự
                    </strong>
                  </div>
                )}
              </div>

              {gh?.clean_notes_text && (
                <div>
                  <div className="text-secondary" style={{ fontSize: 11.5, marginBottom: 4 }}>
                    Bản ghi chú sạch sau khi đi qua phễu GitHub:
                  </div>
                  <pre className="code-block" style={{ maxHeight: 140, overflow: 'auto' }}>
                    {gh.clean_notes_text}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Gemini API Calls History */}
      <section className="bento-card" style={{ flex: 1, minHeight: 260 }}>
        <SectionHeader
          title="Lịch sử gọi Gemini API (đã ẩn khóa bí mật)"
          meta={<span className="mono">{calls.length} lượt gọi</span>}
        />
        <div className="bento-card-body no-pad">
          {calls.length === 0 ? (
            <div className="empty-state">
              <div className="empty-state-title">Chưa ghi nhận lệnh gọi Gemini nào</div>
            </div>
          ) : (
            <table className="data-table">
              <thead>
                <tr>
                  <th style={{ width: 28 }} />
                  <th>Thời điểm</th>
                  <th>Mục đích</th>
                  <th>Mô hình</th>
                  <th>HTTP / Kết thúc</th>
                  <th>Độ trễ</th>
                  <th>Token (Vào / Ra / Tổng)</th>
                </tr>
              </thead>
              <tbody>
                {calls.map((c) => {
                  const isExpanded = expandedCallId === c.call_id;
                  const statusOk = (c.http_status ?? 200) >= 200 && (c.http_status ?? 200) < 300 && !c.error;
                  return (
                    <React.Fragment key={c.call_id}>
                      <tr
                        style={{ cursor: 'pointer' }}
                        onClick={() => setExpandedCallId(isExpanded ? null : c.call_id)}
                      >
                        <td>{isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}</td>
                        <td className="mono text-secondary">{formatTime(c.ts_ms)}</td>
                        <td>
                          <strong>{c.purpose}</strong>
                          {c.turn_id ? <span className="mono text-muted"> · lượt #{c.turn_id}</span> : null}
                        </td>
                        <td className="mono">{c.model || '—'}</td>
                        <td className="mono">
                          <span className={statusOk ? 'text-green' : 'text-red'}>
                            {c.http_status ?? '—'} {c.finish_reason ? `(${c.finish_reason})` : ''}
                          </span>
                          {c.rate_limited_backoff_s ? (
                            <span className="text-amber"> · backoff {c.rate_limited_backoff_s}s</span>
                          ) : null}
                        </td>
                        <td className="mono">{formatMs(c.latency_ms)}</td>
                        <td className="mono">
                          {c.usage_metadata
                            ? `${c.usage_metadata.promptTokenCount ?? 0} / ${c.usage_metadata.candidatesTokenCount ?? 0} / ${c.usage_metadata.totalTokenCount ?? 0}`
                            : '—'}
                        </td>
                      </tr>
                      {isExpanded && (
                        <tr>
                          <td colSpan={7} style={{ background: 'var(--bg-inset)', padding: 10 }}>
                            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
                              <div>
                                <div className="text-secondary" style={{ fontSize: 11.5, marginBottom: 4 }}>
                                  Prompt gửi đi ({c.url || 'endpoint ẩn key'}):
                                </div>
                                <pre className="code-block" style={{ maxHeight: 220, overflow: 'auto' }}>
                                  {c.request_prompt || '—'}
                                </pre>
                              </div>
                              <div>
                                <div className="text-secondary" style={{ fontSize: 11.5, marginBottom: 4 }}>
                                  Phản hồi thô từ Gemini{c.error ? ` (Lỗi: ${c.error})` : ''}:
                                </div>
                                <pre className="code-block" style={{ maxHeight: 220, overflow: 'auto' }}>
                                  {c.raw_response_text || c.error || '—'}
                                </pre>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </section>
    </div>
  );
};
