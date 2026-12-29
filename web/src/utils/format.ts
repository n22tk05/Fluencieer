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

export function branchKindLabel(kind?: string, requestId?: string): string {
  if (kind === 'proactive' || requestId?.startsWith('proactive-')) {
    return 'Chủ động (mở lời)';
  }
  if (kind === 'chained' || requestId?.startsWith('chain-')) {
    return 'Nối tiếp sau Lock (Chained)';
  }
  return 'Ngập ngừng (Pause)';
}

export interface ExplainedTurnTransition {
  badge: string;
  tone: 'blue' | 'green' | 'amber' | 'muted';
  why: string;
  isKeyEvent: boolean;
}

export function explainTurnTransition(tr: {
  from_state?: string;
  to_state?: string;
  trigger_reason?: string;
  silence_ms?: number;
  rms?: number;
  noise_floor?: number;
  snr_ratio?: number;
  has_filler_tail?: boolean;
  has_connector_tail?: boolean;
  has_repetition_tail?: boolean;
  clause_complete?: boolean;
}): ExplainedTurnTransition {
  const reason = (tr.trigger_reason || '').trim();
  const silenceTxt = formatMs(tr.silence_ms);
  const snrTxt = formatFixed(tr.snr_ratio, 2);
  const rmsTxt = formatFixed(tr.rms, 4);
  const nfTxt = formatFixed(tr.noise_floor, 4);

  switch (reason) {
    case 'mic_speech_active':
      return {
        badge: 'Mic có tiếng',
        tone: 'blue',
        why: `Âm lượng mic vượt nhiễu nền (RMS ${rmsTxt} / nền ${nfTxt}, SNR ${snrTxt}) → ghi nhận bạn đang nói và reset im lặng về 0ms.`,
        isKeyEvent: tr.from_state === 'IDLE',
      };
    case 'transcript_speech_active':
      return {
        badge: 'STT có chữ mới',
        tone: 'blue',
        why: `Dù tín hiệu mic yếu (SNR ${snrTxt}), STT vừa trả về thêm chữ mới → giữ trạng thái Đang nói để không cắt lượt sớm.`,
        isKeyEvent: false,
      };
    case 'thinking_pause_trigger': {
      const cues: string[] = [];
      if (!tr.clause_complete) cues.push('câu chưa trọn mệnh đề');
      if (tr.has_filler_tail) cues.push('còn đuôi từ đệm');
      if (tr.has_connector_tail) cues.push('còn đuôi từ nối');
      if (tr.has_repetition_tail) cues.push('có lặp từ ở cuối');
      const cueText = cues.length > 0 ? cues.join(', ') : 'có nội dung mới chưa gợi ý';
      return {
        badge: 'Kích hoạt gợi ý',
        tone: 'green',
        why: `Im lặng ${silenceTxt} (≥ 900ms) và ${cueText} → kích hoạt sinh nhánh gợi ý câu tiếp theo.`,
        isKeyEvent: true,
      };
    }
    case 'thinking_pause_hold': {
      const holdReason = tr.clause_complete
        ? 'câu đã trọn mệnh đề (không cần nhắc tiếp)'
        : 'đoạn câu này đã được gợi ý trước đó';
      return {
        badge: 'Giữ yên (không sinh lại)',
        tone: 'amber',
        why: `Im lặng ${silenceTxt} (≥ 900ms) nhưng ${holdReason} → tạm giữ trạng thái Ngập ngừng, chờ bạn nói tiếp hoặc chốt lượt.`,
        isKeyEvent: false,
      };
    }
    case 'clause_complete_silence':
      return {
        badge: 'Chốt lượt (trọn câu)',
        tone: 'green',
        why: `Câu đã trọn mệnh đề và im lặng đủ ngưỡng chốt (${silenceTxt}) → đóng lượt nói hiện tại.`,
        isKeyEvent: true,
      };
    case 'max_pause_timeout':
      return {
        badge: 'Chốt lượt (hết giờ chờ)',
        tone: 'green',
        why: `Im lặng kéo dài ${silenceTxt} (vượt ngưỡng tối đa 3.5s) → tự động kết thúc lượt và lưu vào lịch sử.`,
        isKeyEvent: true,
      };
    case 'partner_takeover_gap':
      return {
        badge: 'Đối phương tiếp lời',
        tone: 'amber',
        why: `Đối phương nói câu có nội dung thực (không phải tiếng đệm) → nhường lượt và đóng lượt nói của bạn.`,
        isKeyEvent: true,
      };
    case 'idle':
      return {
        badge: 'Về trạng thái chờ',
        tone: 'muted',
        why: `Lượt đã chốt và không còn tín hiệu nói mới → hệ thống giữ trạng thái Chờ.`,
        isKeyEvent: false,
      };
    default:
      return {
        badge: reason || 'Chuyển trạng thái',
        tone: 'muted',
        why: `Chuyển từ ${turnStateLabel(tr.from_state)} sang ${turnStateLabel(tr.to_state)} (im lặng ${silenceTxt}, SNR ${snrTxt}).`,
        isKeyEvent: tr.to_state === 'TURN_END',
      };
  }
}

export interface ExplainedGateDecision {
  title: string;
  explanation: string;
  rawDetail: string;
  glossaryTerm?: string;
}

export function explainGateDecision(gd: {
  gate_type?: string;
  decision?: string;
  detail?: string | number | Record<string, unknown>;
}): ExplainedGateDecision {
  const gateType = (gd.gate_type || '').toLowerCase();
  const decision = (gd.decision || '').toUpperCase();
  const rawDetail =
    gd.detail === undefined || gd.detail === null
      ? ''
      : typeof gd.detail === 'object'
        ? JSON.stringify(gd.detail)
        : String(gd.detail);

  const windowMatch = rawDetail.match(/duck_window_s=([\d.]+)/);
  const duckWin = windowMatch ? `${windowMatch[1]}s` : '1.25s';

  if (gateType === 'ducking' || decision === 'DUCKING_ON' || decision === 'DUCKING_OFF') {
    if (decision === 'DUCKING_ON') {
      return {
        title: 'Cổng Ducking: BẬT (đè loa đối phương)',
        explanation: `Micro bạn vừa có tiếng nói → tạm đè luồng loa đối phương (WASAPI) trong ${duckWin} để tránh giọng bạn hoặc âm dội bị nhận nhầm thành lời đối phương.`,
        rawDetail,
        glossaryTerm: 'Ducking',
      };
    }
    return {
      title: 'Cổng Ducking: TẮT (mở lại loa đối phương)',
      explanation: `Bạn đã ngừng nói quá ${duckWin} → mở lại luồng thu loa đối phương (WASAPI) để nghe và dịch lời đối phương bình thường.`,
      rawDetail,
      glossaryTerm: 'Ducking',
    };
  }

  switch (decision) {
    case 'ACCEPTED':
      return {
        title: `Cổng ${gd.gate_type || 'Hybrid'}: CHẤP NHẬN (ACCEPTED)`,
        explanation: 'Tín hiệu đủ điều kiện hợp lệ → cho phép đi tiếp vào bước sinh nhánh / xử lý.',
        rawDetail,
        glossaryTerm: 'Hybrid Gate',
      };
    case 'TAKEOVER':
      return {
        title: `Cổng ${gd.gate_type || 'Hybrid'}: ĐỐI PHƯƠNG TIẾP LỜI (TAKEOVER)`,
        explanation: 'Đối phương nói câu có nội dung thực → chuyển lượt và kích hoạt gợi ý mở lời đáp lại.',
        rawDetail,
        glossaryTerm: 'Hybrid Gate',
      };
    case 'DEFERRED_STILL_SPEAKING':
      return {
        title: `Cổng ${gd.gate_type || 'Hybrid'}: TẠM HOÃN (đang nói tiếp)`,
        explanation: 'Bạn vừa nói tiếp ngay lúc chuẩn bị sinh gợi ý → hoãn yêu cầu để tránh hiển thị nhánh lỗi thời.',
        rawDetail,
        glossaryTerm: 'Hybrid Gate',
      };
    case 'DEDUP_SAME_PREFIX':
      return {
        title: `Cổng ${gd.gate_type || 'Hybrid'}: BỎ QUA TRÙNG PREFIX`,
        explanation: 'Tiền tố câu nói (prefix) giống hệt lần gọi ngay trước → chặn gọi lại GPU để tránh lặp và tiết kiệm tài nguyên.',
        rawDetail,
        glossaryTerm: 'Prefix',
      };
    case 'BACKCHANNEL_IGNORED':
      return {
        title: `Cổng ${gd.gate_type || 'Hybrid'}: BỎ QUA TIẾNG ĐỆM`,
        explanation: 'Lời đối phương chỉ là tiếng đệm ngắn ("yeah", "uh-huh", "okay"...) → bỏ qua để không cướp lượt của bạn.',
        rawDetail,
        glossaryTerm: 'Backchannel',
      };
    default:
      return {
        title: `Cổng ${gd.gate_type || 'quyết định'}: ${gd.decision || '—'}`,
        explanation: rawDetail ? `Chi tiết cổng quyết định: ${rawDetail}` : 'Quyết định kiểm soát luồng từ Hybrid Gate.',
        rawDetail,
        glossaryTerm: 'Hybrid Gate',
      };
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
