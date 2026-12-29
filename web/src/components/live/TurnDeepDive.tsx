import React, { useMemo, useState } from 'react';
import { Lock, Unlock } from 'lucide-react';
import { useInspectorStore } from '../../store/useInspectorStore';
import type { BranchesGeneratedRecord, LockedBranchRecord } from '../../types/inspector';
import {
  branchKindLabel,
  changeTagLabel,
  changeTagTone,
  explainGateDecision,
  explainTurnTransition,
  formatFixed,
  formatMs,
  formatPct,
  formatScore,
  formatTime,
  gateDecisionTone,
  stageLabel,
  stageTone,
  turnStateLabel,
} from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';
import { StatusDot } from '../common/StatusDot';
import { TermHint } from '../common/TermHint';
import { LatencyWaterfall } from './LatencyWaterfall';

type DeepDiveTab = 'pipeline' | 'prompt' | 'subgraph' | 'json';

export const TurnDeepDive: React.FC = () => {
  const data = useInspectorStore((s) => s.data);
  const selectedTurnId = useInspectorStore((s) => s.selectedTurnId);
  const followLive = useInspectorStore((s) => s.followLive);
  const setFollowLive = useInspectorStore((s) => s.setFollowLive);
  const mode = useInspectorStore((s) => s.mode);

  const [tab, setTab] = useState<DeepDiveTab>('pipeline');
  const [onlyKeyDsp, setOnlyKeyDsp] = useState<boolean>(false);
  const [showRawDsp, setShowRawDsp] = useState<boolean>(true);

  const turn = selectedTurnId !== null ? data.turnsById[selectedTurnId] : undefined;

  const headHash = turn?.branches?.shared_head_hash || turn?.prefill?.shared_head_hash;
  const headText = headHash ? data.promptHeads[headHash] : undefined;

  const chainTimeline = useMemo(() => {
    if (!turn) return [];
    const runs: BranchesGeneratedRecord[] =
      turn.branches_runs && turn.branches_runs.length > 0
        ? turn.branches_runs
        : turn.branches
          ? [turn.branches]
          : [];
    const locks: LockedBranchRecord[] =
      turn.locked_branches && turn.locked_branches.length > 0
        ? turn.locked_branches
        : turn.locked_branch
          ? [turn.locked_branch]
          : [];

    type ChainStep =
      | { kind: 'run'; ts: number; order: number; runIndex: number; run: BranchesGeneratedRecord }
      | { kind: 'lock'; ts: number; order: number; lockIndex: number; lock: LockedBranchRecord };

    const steps: ChainStep[] = [];
    runs.forEach((run, idx) => {
      steps.push({ kind: 'run', ts: run.ts_ms ?? idx * 2, order: idx * 2, runIndex: idx, run });
    });
    locks.forEach((lock, idx) => {
      steps.push({ kind: 'lock', ts: lock.ts_ms ?? idx * 2 + 1, order: idx * 2 + 1, lockIndex: idx, lock });
    });
    steps.sort((a, b) => (a.ts !== b.ts ? a.ts - b.ts : a.order - b.order));
    return steps;
  }, [turn]);

  return (
    <section className="bento-card" aria-label="Phân tích chuyên sâu lượt nói">
      <SectionHeader
        title={turn ? `Phân tích lượt #${turn.turn_id}` : 'Phân tích chuyên sâu lượt nói'}
        meta={
          turn?.branches && (
            <span className="mono">
              {turn.branches.kind === 'proactive' ? 'Chủ động' : 'Ngập ngừng'} · Tổng{' '}
              {formatMs(turn.branches.waterfall?.total_e2e_ms ?? turn.branches.total_ms)}
            </span>
          )
        }
        actions={
          mode === 'live' && (
            <button
              type="button"
              className={`btn btn-sm ${followLive ? 'btn-active' : ''}`}
              onClick={() => setFollowLive(!followLive)}
              title="Tự động cuộn sang lượt mới nhất khi đang trực tiếp"
            >
              {followLive ? <Unlock size={12} /> : <Lock size={12} />}
              <span>{followLive ? 'Theo dõi trực tiếp' : 'Đang khóa lượt'}</span>
            </button>
          )
        }
      />

      <div className="sub-tabs" role="tablist" aria-label="Chế độ xem chi tiết lượt">
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'pipeline'}
          className={`sub-tab ${tab === 'pipeline' ? 'active' : ''}`}
          onClick={() => setTab('pipeline')}
        >
          Luồng xử lý & Waterfall
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'prompt'}
          className={`sub-tab ${tab === 'prompt' ? 'active' : ''}`}
          onClick={() => setTab('prompt')}
        >
          Prompt gốc & 3 GPU Slot
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'subgraph'}
          className={`sub-tab ${tab === 'subgraph' ? 'active' : ''}`}
          onClick={() => setTab('subgraph')}
        >
          Subgraph & Facts
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === 'json'}
          className={`sub-tab ${tab === 'json' ? 'active' : ''}`}
          onClick={() => setTab('json')}
        >
          JSON gốc ({turn?.raw_events.length ?? 0})
        </button>
      </div>

      <div className="bento-card-body">
        {!turn ? (
          <div className="empty-state">
            <div className="empty-state-title">Chọn một lượt nói bên trái để soi trắng luồng xử lý</div>
            <div style={{ fontSize: 12 }}>
              Hiển thị đầy đủ Waterfall, DSP TurnClassifier, điểm GraphRAG 1-hop, nguyên văn Shared Head và số liệu KV-Cache thật của 3 GPU Slot.
            </div>
          </div>
        ) : tab === 'pipeline' ? (
          <div>
            {/* 0. Stage Router & Pure Silence Gate Summary */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <TermHint term="Stage" label="Giai đoạn cuộc họp (StageRouter)" />
                </span>
                <StatusDot
                  tone={stageTone(turn.stage || data.currentStage)}
                  label={stageLabel(turn.stage || data.currentStage)}
                />
              </div>

              {turn.stage_changes && turn.stage_changes.length > 0 ? (
                <div>
                  {turn.stage_changes.map((sc, idx) => (
                    <div key={idx} className="flat-row" style={{ fontSize: 12 }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                        <span>
                          <span className="text-secondary">{stageLabel(sc.prev_stage)}</span> →{' '}
                          <strong className="text-blue">{stageLabel(sc.stage)}</strong>
                          {sc.reason && <span className="text-secondary"> · {sc.reason}</span>}
                        </span>
                        {sc.dwell_count !== undefined && (
                          <span className="mono text-muted">dwell: {sc.dwell_count}</span>
                        )}
                      </div>
                      {sc.signals && Object.keys(sc.signals).length > 0 && (
                        <div className="mono text-muted" style={{ fontSize: 11, marginTop: 2 }}>
                          Tín hiệu:{' '}
                          {Object.entries(sc.signals)
                            .map(([k, v]) => `${k}=${String(v)}`)
                            .join(' · ')}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-secondary" style={{ fontSize: 12 }}>
                  Giữ nguyên giai đoạn <strong className="text-primary">{stageLabel(turn.stage || data.currentStage)}</strong> trong lượt này.
                </div>
              )}

              {(turn.silence_gate || turn.branches?.abstained || turn.branches?.mode === 'SILENCE') && (
                <div
                  className="flat-row"
                  style={{
                    marginTop: 8,
                    paddingLeft: 10,
                    borderLeft: `2px solid ${
                      turn.silence_gate?.abstained || turn.branches?.abstained || turn.branches?.mode === 'SILENCE'
                        ? 'var(--amber)'
                        : 'var(--green)'
                    }`,
                    fontSize: 12,
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 3 }}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontWeight: 500 }}>
                      <TermHint term="Silence Gate" label="Pure Silence Gate:" />
                      <span
                        className={
                          turn.silence_gate?.abstained || turn.branches?.abstained || turn.branches?.mode === 'SILENCE'
                            ? 'text-amber'
                            : 'text-green'
                        }
                      >
                        {turn.silence_gate?.abstained || turn.branches?.abstained || turn.branches?.mode === 'SILENCE'
                          ? 'Giữ im lặng (0 nhánh)'
                          : 'Cho phép sinh nhánh'}
                      </span>
                    </span>
                    {turn.silence_gate?.embed_backend && (
                      <span className="mono text-muted">{turn.silence_gate.embed_backend}</span>
                    )}
                  </div>
                  {turn.silence_gate && (
                    <div className="text-secondary" style={{ display: 'flex', gap: 14, flexWrap: 'wrap', fontSize: 11.5 }}>
                      <span>Lý do: <strong className="text-primary">{turn.silence_gate.reason || '—'}</strong></span>
                      <span>Top Cosine: <strong className="mono text-primary">{formatScore(turn.silence_gate.top_cosine)}</strong></span>
                      <span>Top BM25: <strong className="mono text-primary">{formatScore(turn.silence_gate.top_bm25)}</strong></span>
                      <span>
                        Quán tính chủ đề:{' '}
                        <strong className="text-primary">
                          {turn.silence_gate.topic_inertia_active ? 'Đang bật' : 'Tắt'}
                        </strong>
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>

            {/* 1. Waterfall (flat top section) */}
            <div className="flat-section">
              <LatencyWaterfall waterfall={turn.branches?.waterfall} />
            </div>

            {/* 1.5. Chuỗi Prefix, Nhánh gợi ý & Chọn nhánh (Chaining Flow) */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span>1. Chuỗi Prefix, Nhánh gợi ý & Chọn nhánh</span>
                  <TermHint term="Prefix" label="Prefix" />
                  <TermHint term="Voice Lock" label="Voice Lock" />
                </span>
                <span className="mono text-secondary" style={{ fontWeight: 400, fontSize: 11.5 }}>
                  {chainTimeline.filter((s) => s.kind === 'run').length} lần sinh nhánh ·{' '}
                  {chainTimeline.filter((s) => s.kind === 'lock').length} lần chọn nhánh
                </span>
              </div>

              {chainTimeline.length === 0 ? (
                <div className="text-muted">Chưa có lần sinh nhánh hoặc chọn nhánh nào trong lượt này.</div>
              ) : (
                <div>
                  {chainTimeline.map((step, stepIdx) => {
                    if (step.kind === 'lock') {
                      const lk = step.lock;
                      return (
                        <div key={`lk-${step.lockIndex}-${stepIdx}`} className="lock-event-row">
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              gap: 8,
                              fontSize: 11.5,
                            }}
                          >
                            <strong className="text-blue">
                              Chọn nhánh #{lk.branch_id}
                              {lk.source ? ` (${lk.source})` : ''}
                            </strong>
                            {lk.ts_ms && (
                              <span className="mono text-muted" style={{ fontSize: 11 }}>
                                {formatTime(lk.ts_ms)}
                              </span>
                            )}
                          </div>
                          <div style={{ color: 'var(--text-primary)' }}>
                            {lk.text || '—'}
                          </div>
                        </div>
                      );
                    }

                    const run = step.run;
                    const nextStep = chainTimeline[stepIdx + 1];
                    const matchedLock = nextStep && nextStep.kind === 'lock' ? nextStep.lock : undefined;
                    const activeCount = run.slots.filter((s) => !s.anti_repeat?.dropped).length;
                    const prefixText = run.spoken_prefix ?? '';
                    const prefixWords = prefixText.trim() ? prefixText.trim().split(/\s+/).length : 0;

                    return (
                      <div key={`run-${step.runIndex}-${stepIdx}`} className="chain-run-card">
                        <div className="chain-run-header">
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                            <strong className="mono text-primary">Lần #{step.runIndex + 1}</strong>
                            <span className={`dsp-badge ${run.kind === 'chained' ? 'tone-blue' : run.kind === 'proactive' ? 'tone-green' : 'tone-amber'}`}>
                              {branchKindLabel(run.kind, run.request_id)}
                            </span>
                            <span className="mono text-muted">
                              {run.abstained || run.mode === 'SILENCE'
                                ? 'SILENCE (0)'
                                : `INTENT-RAG(${activeCount}/${run.slots.length})`}
                            </span>
                          </span>
                          <span className="mono text-secondary" style={{ fontSize: 11 }}>
                            {run.ts_ms ? `${formatTime(run.ts_ms)} · ` : ''}
                            E2E {formatMs(run.waterfall?.total_e2e_ms ?? run.total_ms)}
                          </span>
                        </div>

                        {/* Spoken Prefix used for this generation */}
                        <div className="prefix-box">
                          <div className="prefix-box-label">
                            <span>Prefix gửi vào AI (đầu vào sinh nhánh & truy vấn RAG)</span>
                            <span className="mono">{prefixWords} từ</span>
                          </div>
                          <div>
                            {prefixText.trim() ? (
                              `"${prefixText}"`
                            ) : (
                              <span className="text-muted">(rỗng — mở lời mới)</span>
                            )}
                          </div>
                        </div>

                        {/* Slots produced in this run */}
                        {run.slots.length > 0 ? (
                          <div style={{ marginTop: 4 }}>
                            {run.slots.map((slot) => {
                              const effectiveBranchId =
                                slot.branch_id !== undefined ? slot.branch_id : slot.slot_id + 1;
                              const isLockedHere =
                                matchedLock !== undefined &&
                                effectiveBranchId !== null &&
                                matchedLock.branch_id === effectiveBranchId;
                              const isDropped = Boolean(slot.anti_repeat?.dropped);

                              return (
                                <div
                                  key={slot.slot_id}
                                  className={`branch-line ${
                                    isDropped
                                      ? 'branch-dropped'
                                      : isLockedHere
                                        ? 'branch-locked'
                                        : ''
                                  }`}
                                >
                                  <div style={{ minWidth: 0 }}>
                                    <span className="text-secondary" style={{ fontWeight: 500, marginRight: 6 }}>
                                      #{effectiveBranchId ?? slot.slot_id + 1} [{slot.intent_label || `Slot ${slot.slot_id}`}]:
                                    </span>
                                    <span style={{ color: 'var(--text-primary)' }}>
                                      {slot.clean_text || slot.raw_llm_output || '—'}
                                    </span>
                                    {slot.gloss?.text_vi && (
                                      <div className="text-muted" style={{ fontSize: 11, marginTop: 1 }}>
                                        VI: {slot.gloss.text_vi}
                                      </div>
                                    )}
                                  </div>
                                  <span
                                    className={`mono ${
                                      isDropped
                                        ? 'text-amber'
                                        : isLockedHere
                                          ? 'text-blue'
                                          : 'text-muted'
                                    }`}
                                    style={{ fontSize: 11, flexShrink: 0 }}
                                  >
                                    {isDropped
                                      ? 'Bị loại lặp ý'
                                      : isLockedHere
                                        ? `Đã chọn (${matchedLock.source || 'lock'})`
                                        : formatMs(slot.llama_timings?.ttft_ms)}
                                  </span>
                                </div>
                              );
                            })}
                          </div>
                        ) : (
                          <div className="text-muted" style={{ fontSize: 11.5 }}>
                            Không có nhánh nào được sinh trong lần này.
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* 2. STT Raw vs Clean */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span>2. Nhận dạng giọng nói</span>
                  <TermHint term="STT" label="(STT Raw ↔ Clean)" />
                </span>
                <span className="mono text-secondary" style={{ fontWeight: 400, fontSize: 11.5 }}>
                  Nói {formatMs(turn.user_speech_ms)} · Chốt {formatMs(turn.user_finalization_latency_ms)} · Sửa tạm{' '}
                  {turn.user_revision_count ?? '—'} · {turn.user_word_count ?? '—'} từ
                </span>
              </div>
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '1fr 1fr',
                  gap: 16,
                }}
              >
                <div>
                  <div className="text-muted" style={{ fontSize: 11, marginBottom: 3 }}>
                    Văn bản gốc (Raw)
                  </div>
                  <div style={{ color: 'var(--text-secondary)' }}>{turn.user_raw_text || '—'}</div>
                </div>
                <div style={{ borderLeft: '1px solid var(--border)', paddingLeft: 14 }}>
                  <div className="text-muted" style={{ fontSize: 11, marginBottom: 3 }}>
                    Sau lọc từ đệm (Clean)
                  </div>
                  <div style={{ color: 'var(--text-primary)' }}>{turn.user_clean_text || '—'}</div>
                </div>
              </div>
            </div>

            {/* 3. TurnClassifier DSP & Hybrid Gate */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span>3. TurnClassifier DSP & Cổng quyết định</span>
                  <TermHint term="Hybrid Gate" />
                </span>
                {(turn.transitions.length > 0 || turn.gate_decisions.length > 0) && (
                  <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <button
                      type="button"
                      className={`btn btn-sm ${onlyKeyDsp ? 'btn-active' : ''}`}
                      onClick={() => setOnlyKeyDsp((v) => !v)}
                      title="Ẩn các chuyển trạng thái dao động ngắn, chỉ giữ mốc kích hoạt gợi ý & chốt lượt"
                    >
                      {onlyKeyDsp ? 'Đang lọc mốc chính' : 'Chỉ xem mốc chính'}
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${showRawDsp ? 'btn-active' : ''}`}
                      onClick={() => setShowRawDsp((v) => !v)}
                      title="Bật/tắt dòng thông số âm thanh thô (RMS, Nhiễu nền, SNR, HPF)"
                    >
                      {showRawDsp ? 'Ẩn số DSP thô' : 'Hiện số DSP thô'}
                    </button>
                  </div>
                )}
              </div>
              {turn.transitions.length === 0 && turn.gate_decisions.length === 0 ? (
                <div className="text-muted">Chưa ghi nhận chuyển trạng thái DSP cho lượt này.</div>
              ) : (
                (() => {
                  const triggerCount = turn.transitions.filter(
                    (t) => t.trigger_reason === 'thinking_pause_trigger',
                  ).length;
                  const holdCount = turn.transitions.filter(
                    (t) => t.trigger_reason === 'thinking_pause_hold',
                  ).length;
                  const endCount = turn.transitions.filter((t) => t.to_state === 'TURN_END').length;
                  const duckCount = turn.gate_decisions.filter(
                    (g) =>
                      g.gate_type === 'ducking' ||
                      g.decision === 'DUCKING_ON' ||
                      g.decision === 'DUCKING_OFF',
                  ).length;

                  const explainedTransitions = turn.transitions.map((tr) => ({
                    tr,
                    exp: explainTurnTransition(tr),
                  }));
                  const visibleTransitions = onlyKeyDsp
                    ? explainedTransitions.filter((x) => x.exp.isKeyEvent)
                    : explainedTransitions;

                  return (
                    <div>
                      <div
                        className="text-secondary"
                        style={{
                          fontSize: 11.5,
                          marginBottom: 8,
                          display: 'flex',
                          gap: 12,
                          flexWrap: 'wrap',
                        }}
                      >
                        <span>
                          Kích hoạt gợi ý: <strong className="mono text-green">{triggerCount}</strong>
                        </span>
                        <span>
                          Giữ yên (bỏ qua): <strong className="mono text-amber">{holdCount}</strong>
                        </span>
                        <span>
                          Chốt hết lượt: <strong className="mono text-primary">{endCount}</strong>
                        </span>
                        <span>
                          Cổng Ducking: <strong className="mono text-blue">{duckCount}</strong>
                        </span>
                        {onlyKeyDsp && visibleTransitions.length < explainedTransitions.length && (
                          <span className="text-muted">
                            (đang ẩn {explainedTransitions.length - visibleTransitions.length} dao động ngắn)
                          </span>
                        )}
                      </div>

                      {visibleTransitions.map(({ tr, exp }, idx) => (
                        <div key={idx} className="flat-row" style={{ fontSize: 12 }}>
                          <div
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              gap: 8,
                              flexWrap: 'wrap',
                            }}
                          >
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, flexWrap: 'wrap' }}>
                              <span className={`dsp-badge tone-${exp.tone}`}>{exp.badge}</span>
                              <span>
                                <strong>{turnStateLabel(tr.from_state)}</strong> →{' '}
                                <strong className="text-blue">{turnStateLabel(tr.to_state)}</strong>
                              </span>
                              {tr.trigger_reason && (
                                <span className="mono text-muted" style={{ fontSize: 11 }}>
                                  ({tr.trigger_reason})
                                </span>
                              )}
                            </span>
                            <span className="mono text-secondary" style={{ fontSize: 11.5 }}>
                              {tr.ts_ms ? `${formatTime(tr.ts_ms)} · ` : ''}
                              Im lặng: {formatMs(tr.silence_ms)}
                            </span>
                          </div>

                          <div className="dsp-why">
                            <span className="text-muted" style={{ marginRight: 5 }}>
                              Vì sao:
                            </span>
                            {exp.why}
                          </div>

                          {showRawDsp && (
                            <div className="dsp-raw-metrics">
                              <span>
                                <TermHint term="RMS" label="RMS" />{' '}
                                <strong className="mono text-secondary">{formatFixed(tr.rms, 4)}</strong>
                              </span>
                              <span>
                                <TermHint term="Noise Floor" label="Nhiễu nền" />{' '}
                                <strong className="mono text-secondary">{formatFixed(tr.noise_floor, 4)}</strong>
                              </span>
                              <span>
                                <TermHint term="SNR" label="SNR" />{' '}
                                <strong className="mono text-secondary">{formatFixed(tr.snr_ratio, 2)}</strong>
                              </span>
                              <span>
                                <TermHint term="HPF" label="HPF" />{' '}
                                <strong className="mono text-secondary">{tr.hpf_hz ?? 100}Hz</strong>
                              </span>
                              <span>Đuôi từ đệm: {tr.has_filler_tail ? 'Có' : 'Không'}</span>
                              <span>Đuôi từ nối: {tr.has_connector_tail ? 'Có' : 'Không'}</span>
                              <span>Trọn mệnh đề: {tr.clause_complete ? 'Có' : 'Chưa'}</span>
                            </div>
                          )}
                        </div>
                      ))}

                      {turn.gate_decisions.map((gd, idx) => {
                        const explained = explainGateDecision(gd);
                        return (
                          <div key={`gd-${idx}`} className="flat-row" style={{ fontSize: 12 }}>
                            <div
                              style={{
                                display: 'flex',
                                justifyContent: 'space-between',
                                alignItems: 'center',
                                gap: 8,
                                flexWrap: 'wrap',
                              }}
                            >
                              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                                <StatusDot tone={gateDecisionTone(gd.decision)} label={explained.title} />
                                {explained.glossaryTerm && <TermHint term={explained.glossaryTerm} />}
                              </span>
                              <span className="mono text-muted" style={{ fontSize: 11 }}>
                                {gd.ts_ms ? `${formatTime(gd.ts_ms)} · ` : ''}
                                {explained.rawDetail}
                              </span>
                            </div>
                            <div className="dsp-why" style={{ marginBottom: 0 }}>
                              <span className="text-muted" style={{ marginRight: 5 }}>
                                Ý nghĩa:
                              </span>
                              {explained.explanation}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  );
                })()
              )}
            </div>

            {/* 4. Anti-Repeat, Clean-Cut, GlossTrie & Adoption */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                  <span>4. Hậu xử lý nhánh (lần cuối) & Độ bám thực tế</span>
                  <TermHint term="Anti-Repeat" label="Anti-Repeat" />
                  <TermHint term="Clean-Cut" label="Clean-Cut" />
                  <TermHint term="GlossTrie" label="GlossTrie" />
                </span>
              </div>

              {turn.branches?.slots.length ? (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Slot</th>
                      <th>Nội dung sau cắt câu & Chú giải</th>
                      <th>Chống lặp ý</th>
                      <th>Cắt câu / Giới hạn</th>
                      <th>Độ bám</th>
                    </tr>
                  </thead>
                  <tbody>
                    {turn.branches.slots.map((slot) => {
                      const effectiveBranchId =
                        slot.branch_id !== undefined ? slot.branch_id : slot.slot_id + 1;
                      const scoreIdx =
                        slot.branch_id !== undefined
                          ? slot.branch_id !== null
                            ? slot.branch_id - 1
                            : -1
                          : slot.slot_id;
                      const sim =
                        scoreIdx >= 0 ? turn.adoption?.scores_by_branch?.[scoreIdx] : undefined;
                      const isBest =
                        !turn.adoption?.is_ai_miss &&
                        effectiveBranchId !== null &&
                        turn.adoption?.best_matched_branch_id === effectiveBranchId;
                      return (
                        <tr key={slot.slot_id}>
                          <td className="mono" style={{ whiteSpace: 'nowrap' }}>
                            Slot {slot.slot_id}
                            <div className="text-muted" style={{ fontSize: 11 }}>
                              {slot.intent_label || '—'}
                            </div>
                          </td>
                          <td>
                            <div>{slot.clean_text || slot.raw_llm_output || '—'}</div>
                            {slot.gloss?.text_vi && (
                              <div className="text-secondary" style={{ fontSize: 11.5, marginTop: 2 }}>
                                VI: {slot.gloss.text_vi} ({formatMs(slot.gloss.gloss_ms)})
                              </div>
                            )}
                            {slot.gloss?.matched_terms && slot.gloss.matched_terms.length > 0 && (
                              <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
                                Thuật ngữ khớp:{' '}
                                {slot.gloss.matched_terms.map((mt, idx) => (
                                  <span key={idx}>
                                    {idx > 0 ? '; ' : ''}
                                    <span className="text-secondary">{mt.term}</span> ({mt.source === 'overlay' ? 'Overlay' : 'Core'}: {mt.gloss})
                                  </span>
                                ))}
                                <span style={{ marginLeft: 4 }}>
                                  <TermHint term="Overlay" />
                                </span>
                              </div>
                            )}
                          </td>
                          <td className="mono">
                            {slot.anti_repeat ? (
                              <span className={slot.anti_repeat.dropped ? 'text-amber' : 'text-secondary'}>
                                {slot.anti_repeat.dropped ? 'Bị loại' : 'Đạt'} ({formatScore(slot.anti_repeat.overlap_ratio)}/
                                {slot.anti_repeat.threshold ?? 0.65})
                              </span>
                            ) : (
                              '—'
                            )}
                          </td>
                          <td style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                            <div>Lùi S1: {slot.clean_cut_fell_back_to_s1 ? 'Có' : 'Không'}</div>
                            <div className={slot.stopped_limit ? 'text-amber' : ''}>
                              Chạm trần: {slot.stopped_limit ? 'Có' : 'Không'}
                            </div>
                          </td>
                          <td className="mono">
                            {sim !== undefined ? (
                              <strong className={isBest ? 'text-green' : 'text-secondary'}>
                                {formatScore(sim)}
                              </strong>
                            ) : (
                              '—'
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <div className="text-muted">Chưa sinh nhánh cho lượt này.</div>
              )}

              {turn.adoption && (
                <div
                  style={{
                    marginTop: 10,
                    paddingLeft: 10,
                    borderLeft: `2px solid ${turn.adoption.is_ai_miss ? 'var(--red)' : 'var(--green)'}`,
                    fontSize: 12,
                  }}
                >
                  <div
                    className={turn.adoption.is_ai_miss ? 'text-red' : 'text-green'}
                    style={{ fontWeight: 500, marginBottom: 2 }}
                  >
                    {turn.adoption.is_ai_miss
                      ? 'Kết luận đối chiếu: AI gợi ý trượt (AI Miss)'
                      : `Kết luận đối chiếu: Người dùng bám theo nhánh #${turn.adoption.best_matched_branch_id ?? 1} (tương đồng ${formatScore(turn.adoption.best_similarity)})`}
                  </div>
                  <div className="text-secondary">
                    Thực tế đã nói: <span className="text-primary">{turn.adoption.actual_spoken_text || '—'}</span>
                  </div>
                </div>
              )}
            </div>

            {/* 5. Live Graph Change Transitions & Deltas in this Turn */}
            {((turn.change_transitions && turn.change_transitions.length > 0) ||
              (turn.graph_deltas && turn.graph_deltas.length > 0)) && (
              <div className="flat-section">
                <div className="flat-section-title">
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <TermHint term="Change" label="Biến động đồ thị sống (Phase 2)" />
                  </span>
                </div>
                {turn.change_transitions?.map((ct, idx) => (
                  <div key={`ct-${idx}`} className="flat-row" style={{ fontSize: 12 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                      <span>
                        <strong>{ct.node_title || ct.node_id}</strong>
                        {ct.fact_text && <span className="text-secondary"> · {ct.fact_text}</span>}
                      </span>
                      <StatusDot
                        tone={changeTagTone(ct.to_change)}
                        label={`${ct.from_change ? `${ct.from_change} → ` : ''}${changeTagLabel(ct.to_change) || ct.to_change || '—'}`}
                      />
                    </div>
                    {(ct.doc_value || ct.live_value) && (
                      <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginTop: 3 }}>
                        Doc: <span className="text-primary">{ct.doc_value || '—'}</span> · Live:{' '}
                        <span className="text-primary">{ct.live_value || '—'}</span>
                      </div>
                    )}
                  </div>
                ))}
                {turn.graph_deltas?.map((gd, idx) => (
                  <div key={`gd-${idx}`} className="flat-row text-secondary" style={{ fontSize: 11.5 }}>
                    <TermHint term="Graph Delta" label="Gộp Graph Delta:" />{' '}
                    <span className="mono text-primary">
                      +{Array.isArray(gd.added_nodes) ? gd.added_nodes.length : gd.added_nodes ?? 0} nút ·{' '}
                      ~{Array.isArray(gd.updated_nodes) ? gd.updated_nodes.length : gd.updated_nodes ?? 0} cập nhật ·{' '}
                      +{gd.added_facts ?? 0} ý · {gd.changes_count ?? 0} biến động
                    </span>{' '}
                    ({gd.applied_at_turn_end ? 'tại TURN_END' : 'tức thì'})
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : tab === 'prompt' ? (
          <div>
            {/* Shared Head Header */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <TermHint term="Shared Head" label="Shared Head dùng chung cho 3 GPU Slot" />
                  {headHash && <span className="mono text-muted">#{headHash}</span>}
                </span>
                {turn.branches && (
                  <StatusDot
                    tone={turn.branches.kv_head_matched_prefill ? 'green' : 'amber'}
                    label={
                      turn.branches.kv_head_matched_prefill
                        ? 'Hash khớp · Tái sử dụng KV-Cache'
                        : 'Hash đổi · Tính lại KV-Cache'
                    }
                  />
                )}
              </div>

              {turn.prefill && (
                <div style={{ fontSize: 11.5, color: 'var(--text-secondary)', marginBottom: 8, display: 'flex', gap: 16, flexWrap: 'wrap' }}>
                  <span>
                    <TermHint term="Prefill" label="Prefill" /> <strong className="mono text-primary">{formatMs(turn.prefill.prefill_ms)}</strong>
                  </span>
                  <span>cache_n: <strong className="mono text-primary">{turn.prefill.cache_n ?? '—'}</strong></span>
                  {turn.prefill.min_cache_n !== undefined && (
                    <span>min_cache_n: <strong className="mono text-primary">{turn.prefill.min_cache_n}</strong></span>
                  )}
                  <span>prompt_n: <strong className="mono text-primary">{turn.prefill.prompt_n ?? '—'}</strong></span>
                </div>
              )}

              <pre className="code-block" style={{ maxHeight: 230, overflow: 'auto' }}>
                {headText || 'Chưa nhận được nội dung Shared Head cho mã hash này.'}
              </pre>
            </div>

            {/* 3 GPU Slot KV-Cache Table */}
            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <span>Hiệu năng thực tế 3 GPU Slot</span>
                  <TermHint term="KV" label="(KV-Cache" />
                  <span>&</span>
                  <TermHint term="TTFT" label="TTFT)" />
                </span>
              </div>

              {turn.branches?.slots.length ? (
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Slot</th>
                      <th>Temp</th>
                      <th>cache_n</th>
                      <th>prompt_n</th>
                      <th>KV Hit %</th>
                      <th>TTFT</th>
                      <th>Decode</th>
                      <th>Tốc độ</th>
                      <th>Hủy / Trần</th>
                    </tr>
                  </thead>
                  <tbody>
                    {turn.branches.slots.map((slot) => {
                      const t = slot.llama_timings;
                      return (
                        <tr key={slot.slot_id}>
                          <td>
                            <strong className="mono">Slot {slot.slot_id}</strong>
                            <div className="text-muted" style={{ fontSize: 11 }}>{slot.intent_label}</div>
                          </td>
                          <td className="mono text-secondary">{slot.temperature ?? '—'}</td>
                          <td className="mono text-green">{t?.cache_n ?? '—'}</td>
                          <td className="mono">{t?.prompt_n ?? '—'}</td>
                          <td className="mono">
                            <strong className={(t?.kv_hit_pct ?? 0) >= 80 ? 'text-green' : 'text-amber'}>
                              {formatPct(t?.kv_hit_pct, 1)}
                            </strong>
                          </td>
                          <td className="mono">{formatMs(t?.ttft_ms)}</td>
                          <td className="mono">{formatMs(t?.decode_ms)}</td>
                          <td className="mono">{formatFixed(t?.tok_per_s, 1) !== '—' ? `${formatFixed(t?.tok_per_s, 1)} tok/s` : '—'}</td>
                          <td className="mono text-secondary" style={{ fontSize: 11.5 }}>
                            abort {formatMs(t?.abort_ms)} · limit {slot.stopped_limit ? 'có' : 'không'}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              ) : (
                <div className="text-muted">Chưa có thông số GPU Slot cho lượt này.</div>
              )}
            </div>

            {/* 3 Slot Tails */}
            {turn.branches?.slots.length ? (
              <div className="flat-section">
                <div className="flat-section-title">
                  <TermHint term="Slot Tail" label="Đuôi lệnh riêng của từng Slot (~35 token)" />
                </div>
                {turn.branches.slots.map((slot) => (
                  <div key={slot.slot_id} className="flat-row">
                    <div style={{ fontSize: 11.5, fontWeight: 500, color: 'var(--text-secondary)', marginBottom: 3 }}>
                      Slot {slot.slot_id} ({slot.intent_label || '—'})
                    </div>
                    <div className="mono" style={{ fontSize: 11.5, color: 'var(--text-primary)' }}>
                      {slot.slot_tail_text || '—'}
                    </div>
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        ) : tab === 'subgraph' ? (
          <div>
            {!turn.retrieval ? (
              <div className="text-muted">Chưa có dữ liệu truy xuất GraphRAG cho lượt này.</div>
            ) : (
              <>
                <div className="flat-section">
                  <div className="compact-kv-group">
                    <div className="kv-item">
                      <TermHint term="Seed" label="Seed đã chọn:" />
                      <strong className="mono text-blue">{turn.retrieval.selected_seed_id || '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Lý do:</span>
                      <strong>{turn.retrieval.selection_reason || '—'}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Truy xuất:</span>
                      <strong className="mono">{formatMs(turn.retrieval.retrieval_ms)}</strong>
                    </div>
                    <div className="kv-item">
                      <span>Subgraph:</span>
                      <strong className="mono">{turn.retrieval.subgraph_tokens ?? '—'} tok</strong>
                    </div>
                    {turn.retrieval.last_covered_fact_id && (
                      <div className="kv-item">
                        <TermHint term="Fact Links" label="Fact vừa phủ:" />
                        <strong className="mono text-green">{turn.retrieval.last_covered_fact_id}</strong>
                      </div>
                    )}
                    {turn.retrieval.linked_anchor_ids && turn.retrieval.linked_anchor_ids.length > 0 && (
                      <div className="kv-item">
                        <span>Neo theo Sub-Graph:</span>
                        <strong className="mono text-blue">
                          {turn.retrieval.linked_anchor_ids.join(', ')}
                        </strong>
                      </div>
                    )}
                  </div>
                </div>

                {/* Seed Candidates */}
                {turn.retrieval.seed_candidates && turn.retrieval.seed_candidates.length > 0 && (
                  <div className="flat-section">
                    <div className="flat-section-title">
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
                        <span>Ứng viên Seed Node</span>
                        <TermHint term="Cosine" label="Cosine" />
                        <TermHint term="BM25" label="BM25" />
                      </span>
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Nút</th>
                          <th>Cosine</th>
                          <th>Norm BM25</th>
                          <th>Tổng điểm</th>
                        </tr>
                      </thead>
                      <tbody>
                        {turn.retrieval.seed_candidates.map((cand) => {
                          const selected = cand.node_id === turn.retrieval?.selected_seed_id;
                          return (
                            <tr key={cand.node_id}>
                              <td>
                                <strong className={selected ? 'text-blue' : ''}>{cand.title}</strong>{' '}
                                <span className="mono text-muted">({cand.node_id})</span>
                                {selected && <span className="text-blue" style={{ marginLeft: 6, fontSize: 11 }}>· Đang chọn</span>}
                              </td>
                              <td className="mono">{formatScore(cand.cosine)}</td>
                              <td className="mono">{formatScore(cand.norm_bm25)}</td>
                              <td className="mono"><strong>{formatScore(cand.total_score)}</strong></td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}

                {/* 1-Hop Neighbor Candidates including dropped < 0.32 */}
                {turn.retrieval.neighbor_candidates && turn.retrieval.neighbor_candidates.length > 0 && (
                  <div className="flat-section">
                    <div className="flat-section-title">
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                        <TermHint term="1-hop" label="Hàng xóm 1-hop (gồm cả nút rớt sàn" />
                        <TermHint term="Relevance Floor" label="0.32)" />
                      </span>
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Nút lân cận</th>
                          <th>Quan hệ</th>
                          <th>Liên quan</th>
                          <th>Cạnh</th>
                          <th>Độ mới</th>
                          <th>Tổng</th>
                          <th>Trạng thái</th>
                        </tr>
                      </thead>
                      <tbody>
                        {turn.retrieval.neighbor_candidates.map((nb) => (
                          <tr key={nb.node_id}>
                            <td>
                              <strong>{nb.title}</strong>{' '}
                              <span className="mono text-muted">({nb.node_id})</span>
                            </td>
                            <td className="mono text-secondary">{nb.rel || '—'}</td>
                            <td className="mono">{formatScore(nb.relevance)}</td>
                            <td className="mono">{formatScore(nb.edge_score ?? nb.weight)}</td>
                            <td className="mono">{formatScore(nb.novelty)}</td>
                            <td className="mono"><strong>{formatScore(nb.total_score)}</strong></td>
                            <td>
                              {nb.selected ? (
                                <span className="text-green">Được chọn</span>
                              ) : (
                                <span className="text-amber">Bị loại ({nb.drop_reason || '< 0.32'})</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}

                {/* Facts Covered in This Turn */}
                <div className="flat-section">
                  <div className="flat-section-title">
                    <span>Ý chính (FactItem) vừa được đánh dấu đã nói</span>
                  </div>
                  {turn.facts_covered.length === 0 ? (
                    <div className="text-muted">Chưa có FactItem mới chuyển sang trạng thái đã nói trong lượt này.</div>
                  ) : (
                    <div>
                      {turn.facts_covered.map((fc, i) => (
                        <div key={i} className="flat-row" style={{ fontSize: 12 }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8 }}>
                            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                              <span className="status-dot dot-green" />
                              <strong className="text-primary">{fc.fact_text || `Fact #${fc.fact_index}`}</strong>
                            </span>
                            <span className="mono text-secondary">
                              {fc.matched_by} · điểm {formatScore(fc.score)} · {formatMs(fc.mark_ms)}
                            </span>
                          </div>
                          <div className="mono text-muted" style={{ fontSize: 11, paddingLeft: 13 }}>
                            Nút: {fc.node_id} · Số lần nhắc mới: {fc.new_mention_count ?? '—'}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Formatted Subgraph Text */}
                {turn.retrieval.formatted_subgraph_text && (
                  <div className="flat-section">
                    <div className="flat-section-title">
                      <span>Văn bản Subgraph bơm vào Prompt</span>
                    </div>
                    <pre className="code-block">{turn.retrieval.formatted_subgraph_text}</pre>
                  </div>
                )}
              </>
            )}
          </div>
        ) : (
          /* Tab 4: Raw JSON */
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div className="text-secondary" style={{ fontSize: 12 }}>
              Toàn bộ phong bì sự kiện JSON gốc ghi nhận cho lượt #{turn.turn_id}:
            </div>
            <pre className="code-block" style={{ maxHeight: 'calc(100vh - 280px)', overflow: 'auto' }}>
              {JSON.stringify(turn.raw_events, null, 2)}
            </pre>
          </div>
        )}
      </div>
    </section>
  );
};
