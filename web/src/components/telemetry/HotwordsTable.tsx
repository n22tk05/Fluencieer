import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import { formatScore, toFiniteNumber } from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';
import { TermHint } from '../common/TermHint';

type HotwordTier = 'all' | 'deepgram' | 'pinned' | 'filtered';

export const HotwordsTable: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const [tier, setTier] = useState<HotwordTier>('all');
  const [query, setQuery] = useState('');

  const hw = data.hotwords;
  const hits = data.hotwordHits ?? {};

  const allTerms = Array.isArray(hw?.all_terms) ? hw.all_terms : [];
  const deepgramTerms = Array.isArray(hw?.deepgram_keyterms) ? hw.deepgram_keyterms : [];
  const pinnedTerms = Array.isArray(hw?.pinned_terms) ? hw.pinned_terms : [];
  const filteredOut = Array.isArray(hw?.filtered_out) ? hw.filtered_out : [];
  const scoresMap = hw?.scores && typeof hw.scores === 'object' ? hw.scores : {};

  const deepgramSet = useMemo(() => new Set(deepgramTerms), [deepgramTerms]);
  const pinnedSet = useMemo(() => new Set(pinnedTerms), [pinnedTerms]);

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (tier === 'filtered') {
      return filteredOut
        .map((item) =>
          typeof item === 'string'
            ? { term: item, reason: 'filtered' }
            : { term: String(item?.term ?? ''), reason: String(item?.reason ?? 'filtered') },
        )
        .filter((item) => item.term.length > 0)
        .filter((item) => !q || item.term.toLowerCase().includes(q) || item.reason.toLowerCase().includes(q))
        .map((item) => ({
          term: item.term,
          tierLabel: 'Bị loại',
          score: toFiniteNumber(scoresMap[item.term]),
          hits: toFiniteNumber(hits[item.term]?.hit_count) ?? 0,
          note: item.reason,
          isFiltered: true,
        }));
    }

    const sourceList =
      tier === 'deepgram'
        ? deepgramTerms
        : tier === 'pinned'
          ? pinnedTerms
          : allTerms;

    return sourceList
      .filter((t): t is string => typeof t === 'string' && t.length > 0)
      .filter((t) => !q || t.toLowerCase().includes(q))
      .map((term) => {
        const tiers: string[] = [];
        if (pinnedSet.has(term)) tiers.push('Pinned 15');
        if (deepgramSet.has(term)) tiers.push('Deepgram 25');
        if (tiers.length === 0) tiers.push('Toàn bộ');
        const hitEntry = hits[term];
        return {
          term,
          tierLabel: tiers.join(' · '),
          score: toFiniteNumber(scoresMap[term]),
          hits: toFiniteNumber(hitEntry?.hit_count) ?? 0,
          note: hitEntry?.last_turn_id ? `Lượt #${hitEntry.last_turn_id}` : '—',
          isFiltered: false,
        };
      })
      .sort((a, b) => b.hits - a.hits || (b.score ?? -1) - (a.score ?? -1));
  }, [allTerms, deepgramTerms, pinnedTerms, filteredOut, scoresMap, hits, tier, query, deepgramSet, pinnedSet]);

  const hasAnyHotwords = allTerms.length > 0 || deepgramTerms.length > 0 || filteredOut.length > 0;

  return (
    <section className="bento-card span-7" aria-label="Bảng Hotwords 3 tầng">
      <SectionHeader
        title="Hotwords 3 tầng & Lượt trúng"
        termHint="Keyterms"
        actions={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
            <div style={{ position: 'relative', display: 'inline-flex', alignItems: 'center' }}>
              <Search size={12} style={{ position: 'absolute', left: 7, color: 'var(--text-muted)' }} />
              <input
                type="text"
                className="input"
                placeholder="Lọc từ khóa..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                style={{ paddingLeft: 24, width: 125 }}
              />
            </div>
            <div className="seg-group">
              <button
                type="button"
                className={`seg-btn ${tier === 'all' ? 'active' : ''}`}
                onClick={() => setTier('all')}
              >
                Toàn bộ ({allTerms.length})
              </button>
              <button
                type="button"
                className={`seg-btn ${tier === 'deepgram' ? 'active' : ''}`}
                onClick={() => setTier('deepgram')}
              >
                Deepgram ({deepgramTerms.length}/25)
              </button>
              <button
                type="button"
                className={`seg-btn ${tier === 'pinned' ? 'active' : ''}`}
                onClick={() => setTier('pinned')}
              >
                Pinned ({pinnedTerms.length}/15)
              </button>
              <button
                type="button"
                className={`seg-btn ${tier === 'filtered' ? 'active' : ''}`}
                onClick={() => setTier('filtered')}
              >
                Bị loại ({filteredOut.length})
              </button>
            </div>
          </div>
        }
      />

      <div className="bento-card-body no-pad">
        {rows.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state-title">
              {hasAnyHotwords ? 'Không có từ khóa nào khớp bộ lọc hiện tại' : 'Chưa trích xuất hotwords'}
            </div>
            <div style={{ fontSize: 12 }}>
              {hasAnyHotwords
                ? 'Thử xóa ô tìm kiếm hoặc chuyển sang tầng khác để xem đầy đủ danh sách.'
                : 'Nạp tài liệu chuẩn bị hoặc GitHub context để hệ thống phân tầng Deepgram 25 và Pinned 15.'}
            </div>
          </div>
        ) : (
          <table className="data-table">
            <thead>
              <tr>
                <th>Thuật ngữ</th>
                <th>
                  <TermHint term="Pinned" label="Tầng áp dụng" />
                </th>
                <th>Điểm ưu tiên</th>
                <th>Số lần trúng (Hit)</th>
                <th>{tier === 'filtered' ? 'Lý do loại' : 'Lần trúng gần nhất'}</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => (
                <tr key={`${r.term}-${idx}`}>
                  <td className="mono">
                    <strong className={r.isFiltered ? 'text-red' : r.hits > 0 ? 'text-green' : ''}>
                      {r.term}
                    </strong>
                  </td>
                  <td className="text-secondary">{r.tierLabel}</td>
                  <td className="mono">{formatScore(r.score)}</td>
                  <td className="mono">
                    <strong className={r.hits > 0 ? 'text-green' : 'text-muted'}>{r.hits}</strong>
                  </td>
                  <td className={`mono ${r.isFiltered ? 'text-amber' : 'text-secondary'}`}>{r.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </section>
  );
};
