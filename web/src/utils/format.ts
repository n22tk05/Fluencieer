export function toFiniteNumber(val: unknown): number | null {
  if (typeof val === 'number' && Number.isFinite(val)) return val;
  if (typeof val === 'string' && val.trim() !== '') {
    const parsed = Number(val);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

export function formatFixed(val: unknown, digits = 2, fallback = '—'): string {
  const num = toFiniteNumber(val);
  if (num === null) return fallback;
  return num.toFixed(digits);
}

export function formatMs(ms?: unknown): string {
  const num = toFiniteNumber(ms);
  if (num === null) return '—';
  if (num >= 1000) return `${(num / 1000).toFixed(2)}s`;
  return `${Math.round(num)}ms`;
}

export function formatTime(tsMs?: unknown): string {
  const num = toFiniteNumber(tsMs);
  if (num === null || num <= 0) return '--:--:--';
  const d = new Date(num);
  if (Number.isNaN(d.getTime())) return '--:--:--';
  return d.toLocaleTimeString('vi-VN', { hour12: false });
}

export function formatBytes(bytes?: unknown): string {
  const num = toFiniteNumber(bytes);
  if (num === null) return '—';
  if (num < 1024) return `${Math.round(num)} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatPct(val?: unknown, digits = 0): string {
  const num = toFiniteNumber(val);
  if (num === null) return '—';
  return `${num.toFixed(digits)}%`;
}

export function formatScore(val?: unknown, digits = 2): string {
  const num = toFiniteNumber(val);
  if (num === null) return '—';
  return num.toFixed(digits);
}

export function turnStateLabel(state?: string): string {
  switch (state) {
    case 'SPEAKING':
      return 'Đang nói';
    case 'THINKING_PAUSE':
      return 'Ngập ngừng';
    case 'TURN_END':
      return 'Hết lượt';
    case 'IDLE':
    default:
      return 'Chờ';
  }
}

export function turnStateTone(state?: string): 'blue' | 'amber' | 'green' | 'muted' {
  switch (state) {
    case 'SPEAKING':
      return 'blue';
    case 'THINKING_PAUSE':
      return 'amber';
    case 'TURN_END':
      return 'green';
    default:
      return 'muted';
  }
}

export function gateDecisionTone(decision?: string): 'green' | 'amber' | 'red' | 'blue' | 'muted' {
  switch (decision) {
    case 'ACCEPTED':
    case 'TAKEOVER':
      return 'green';
    case 'DEFERRED_STILL_SPEAKING':
    case 'DEDUP_SAME_PREFIX':
    case 'BACKCHANNEL_IGNORED':
    case 'DUCKING_ON':
      return 'amber';
    case 'DUCKING_OFF':
      return 'blue';
    default:
      return 'muted';
  }
}

export function stageLabel(stage?: string | null): string {
  switch (stage) {
    case 'present':
      return 'Trình bày / Giải thích';
    case 'qa':
      return 'Hỏi đáp / Làm rõ';
    case 'negotiate':
      return 'Đàm phán / Thỏa hiệp';
    case 'close':
      return 'Chốt việc / Bước tiếp';
    default:
      return 'Trình bày / Giải thích';
  }
}

export function stageShortLabel(stage?: string | null): string {
  switch (stage) {
    case 'present':
      return 'Trình bày';
    case 'qa':
      return 'Hỏi đáp';
    case 'negotiate':
      return 'Đàm phán';
    case 'close':
      return 'Chốt việc';
    default:
      return 'Trình bày';
  }
}

export function stageTone(stage?: string | null): 'blue' | 'amber' | 'green' | 'muted' {
  switch (stage) {
    case 'present':
      return 'blue';
    case 'qa':
      return 'muted';
    case 'negotiate':
      return 'amber';
    case 'close':
      return 'green';
    default:
      return 'blue';
  }
}

export function nodeTypeLabel(nodeType?: string | null): string {
  switch ((nodeType || '').toLowerCase()) {
    case 'subject':
    case 'project':
      return 'Đối tượng / Sản phẩm';
    case 'problem':
    case 'issue':
      return 'Vấn đề / Điểm nghẽn';
    case 'mechanism':
    case 'feature':
    case 'concept':
      return 'Cơ chế / Cách làm';
    case 'evidence':
    case 'metric':
      return 'Bằng chứng / Chỉ số';
    case 'boundary':
      return 'Ranh giới / Chính sách';
    case 'action':
    case 'commit':
      return 'Hành động / Bước tiếp';
    default:
      return nodeType || 'Nút tri thức';
  }
}

export function originLabel(origin?: string | null): string {
  switch ((origin || '').toLowerCase()) {
    case 'partner_live':
      return 'Đối phương nêu (Live)';
    case 'user_commitment':
      return 'Cam kết của bạn';
    case 'doc':
    default:
      return 'Tài liệu gốc (Doc)';
  }
}

export function changeTagLabel(change?: string | null): string {
  switch ((change || '').toLowerCase()) {
    case 'gap':
      return 'Chênh lệch (gap)';
    case 'override':
      return 'Ghi đè (override)';
    case 'final':
      return 'Đã chốt (final)';
    default:
      return '';
  }
}

export function changeTagTone(change?: string | null): 'amber' | 'blue' | 'green' | 'muted' {
  switch ((change || '').toLowerCase()) {
    case 'gap':
      return 'amber';
    case 'override':
      return 'blue';
    case 'final':
      return 'green';
    default:
      return 'muted';
  }
}

export function factTypeLabel(factType?: string | null): string {
  switch ((factType || '').toLowerCase()) {
    case 'definition':
      return 'Định nghĩa';
    case 'capability':
      return 'Tính năng';
    case 'metric':
      return 'Số liệu';
    case 'constraint':
      return 'Giới hạn';
    case 'step':
      return 'Bước';
    case 'trade_off':
      return 'Đánh đổi';
    default:
      return factType ? String(factType) : '';
  }
}

export function factLinkRelLabel(rel?: string | null): string {
  switch ((rel || '').toLowerCase()) {
    case 'elaborates':
      return 'mở rộng →';
    case 'contrasts_with':
      return 'so sánh →';
    case 'proves':
      return 'chứng minh →';
    case 'leads_to':
      return 'dẫn tới →';
    default:
      return rel ? `${rel} →` : 'liên kết →';
  }
}

export function normalizeFact(
  f:
    | string
    | {
        id?: string;
        fact_type?: string;
        type?: string;
        text?: string;
        links?: Array<{ target_id?: string; rel?: string }>;
        covered?: boolean;
        score?: number;
        matched_by?: string;
        turn_id?: number | null;
        origin?: string;
        change?: string | null;
        doc_value?: string | null;
        live_value?: string | null;
        ordered?: boolean;
        superseded?: boolean;
      }
    | null
    | undefined,
) {
  if (!f) {
    return {
      id: '',
      fact_type: '',
      text: '',
      links: [] as Array<{ target_id: string; rel: string }>,
      covered: false,
      superseded: false,
    };
  }
  if (typeof f === 'string') {
    return {
      id: '',
      fact_type: '',
      text: f,
      links: [] as Array<{ target_id: string; rel: string }>,
      covered: false,
      superseded: false,
    };
  }
  const links = Array.isArray(f.links)
    ? f.links
        .filter((l): l is { target_id: string; rel?: string } => Boolean(l && typeof l.target_id === 'string' && l.target_id.trim()))
        .map((l) => ({
          target_id: l.target_id.trim(),
          rel: typeof l.rel === 'string' && l.rel.trim() ? l.rel.trim() : 'elaborates',
        }))
    : [];
  return {
    id: typeof f.id === 'string' ? f.id : '',
    fact_type: typeof f.fact_type === 'string' ? f.fact_type : typeof f.type === 'string' ? f.type : '',
    text: typeof f.text === 'string' ? f.text : String(f.text ?? ''),
    links,
    covered: Boolean(f.covered),
    score: toFiniteNumber(f.score) ?? undefined,
    matched_by: f.matched_by,
    turn_id: f.turn_id,
    origin: f.origin,
    change: f.change ?? null,
    doc_value: f.doc_value ?? null,
    live_value: f.live_value ?? null,
    ordered: Boolean(f.ordered),
    superseded: Boolean(f.superseded),
  };
}
