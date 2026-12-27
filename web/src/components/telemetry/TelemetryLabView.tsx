import React, { useMemo } from 'react';
import { useInspectorStore } from '../../store/useInspectorStore';
import {
  formatFixed,
  formatMs,
  formatPct,
  toFiniteNumber,
  turnStateLabel,
  turnStateTone,
} from '../../utils/format';
import { SectionHeader } from '../common/SectionHeader';
import { StatusDot } from '../common/StatusDot';
import { TermHint } from '../common/TermHint';
import { AudioMeterCanvas } from './AudioMeterCanvas';
import { HotwordsTable } from './HotwordsTable';

export const TelemetryLabView: React.FC = () => {
  const data = useInspectorStore((s) => s.data);

  const audioMeters = Array.isArray(data.audioMeters) ? data.audioMeters : [];
  const latestMeter = audioMeters.length > 0 ? audioMeters[audioMeters.length - 1] : null;
  const stats = data.windowStats;
  const sttUser = data.sttStatus?.user;
  const sttPartner = data.sttStatus?.partner;

  const llmSummary = useMemo(() => {
    const slotStats = [0, 1, 2].map((slotId) => ({
      slotId,
      runs: 0,
      cacheN: 0,
      promptN: 0,
      kvHitSum: 0,
      kvHitCount: 0,
      ttftSum: 0,
      ttftCount: 0,
      tokPerSSum: 0,
      tokPerSCount: 0,
      stoppedLimitCount: 0,
      abortMax: 0,
    }));

    let prefillSum = 0;
    let prefillCount = 0;
    let totalSlotRuns = 0;

    for (const tid of data.turnOrder) {
      const turn = data.turnsById[tid];
      const pfMs = toFiniteNumber(turn?.prefill?.prefill_ms);
      if (pfMs !== null) {
        prefillSum += pfMs;
        prefillCount += 1;
      }
      const slots = Array.isArray(turn?.branches?.slots) ? turn.branches.slots : [];
      for (const s of slots) {
        const slotIdx = toFiniteNumber(s?.slot_id);
        if (slotIdx === null) continue;
        const bucket = slotStats[slotIdx];
        if (!bucket) continue;
        bucket.runs += 1;
        totalSlotRuns += 1;
        const t = s.llama_timings;
        if (t && typeof t === 'object') {
          const cacheN = toFiniteNumber(t.cache_n);
          const promptN = toFiniteNumber(t.prompt_n);
          const kvHit = toFiniteNumber(t.kv_hit_pct);
          const ttft = toFiniteNumber(t.ttft_ms);
          const tokPerS = toFiniteNumber(t.tok_per_s);
          const abortMs = toFiniteNumber(t.abort_ms);
          if (cacheN !== null) bucket.cacheN = cacheN;
          if (promptN !== null) bucket.promptN = promptN;
          if (kvHit !== null) {
            bucket.kvHitSum += kvHit;
            bucket.kvHitCount += 1;
          }
          if (ttft !== null) {
            bucket.ttftSum += ttft;
            bucket.ttftCount += 1;
          }
          if (tokPerS !== null) {
            bucket.tokPerSSum += tokPerS;
            bucket.tokPerSCount += 1;
          }
          if (abortMs !== null && abortMs > bucket.abortMax) bucket.abortMax = abortMs;
        }
        if (s.stopped_limit) bucket.stoppedLimitCount += 1;
      }
    }

    return {
      slots: slotStats,
      totalSlotRuns,
      avgPrefillMs: prefillCount > 0 ? prefillSum / prefillCount : null,
    };
  }, [data.turnOrder, data.turnsById]);

  const wpmVal = toFiniteNumber(stats?.wpm);
  const fillerVal = toFiniteNumber(stats?.filler_rate_pct);
  const rssVal = toFiniteNumber(data.latestHealth?.rss_mb);

  const geminiTr = toFiniteNumber(data.translationCounts?.gemini) ?? 0;
  const envit5Tr = toFiniteNumber(data.translationCounts?.envit5_local) ?? 0;
  const totalTranslations = geminiTr + envit5Tr;
  const geminiShare = totalTranslations > 0 ? (geminiTr / totalTranslations) * 100 : null;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minHeight: 0 }}>
      {/* Quiet Single-Line STT Cadence KPI Strip */}
      <div className="compact-strip">
        <div className="compact-kv-group">
          <div className="kv-item">
            <TermHint term="WPM" label="Tốc độ nói (WPM):" />
            <strong className="mono">{wpmVal !== null ? Math.round(wpmVal) : '—'}</strong>
          </div>
          <div className="kv-item">
            <span>Tỷ lệ từ đệm (Filler):</span>
            <strong className={`mono ${(fillerVal ?? 0) > 10 ? 'text-amber' : ''}`}>
              {formatPct(fillerVal, 1)}
            </strong>
          </div>
          <div className="kv-item">
            <span>Ngập ngừng/phút:</span>
            <strong className="mono">{formatFixed(stats?.pauses_per_min, 1)}</strong>
          </div>
          <div className="kv-item">
            <span>Sửa tạm TB/lượt:</span>
            <strong className="mono">{formatFixed(stats?.interim_revisions_per_turn, 1)}</strong>
          </div>
          <div className="kv-item">
            <span>Nói TB / Im lặng TB:</span>
            <strong className="mono">
              {formatMs(stats?.avg_speech_ms)} / {formatMs(stats?.avg_silence_ms)}
            </strong>
          </div>
          <div className="kv-item">
            <span>Tỷ lệ trúng Hotword:</span>
            <strong className="mono text-green">{formatPct(stats?.hotword_hit_rate, 1)}</strong>
          </div>
        </div>
        <div className="kv-item">
          <TermHint term="RSS" label="RAM:" />
          <strong className="mono">{rssVal !== null ? `${Math.round(rssVal)} MB` : '—'}</strong>
        </div>
      </div>

      {/* Asymmetric Hierarchy-First Bento Grid (flat interior sections, no box-in-box clutter) */}
      <div className="telemetry-bento">
        {/* Top Left (8 cols): Dominant Dual-Audio RMS / Noise Floor / Partner RMS Canvas */}
        <section className="bento-card span-8" aria-label="Biểu đồ âm thanh hai chiều DSP">
          <SectionHeader
            title="Âm thanh hai chiều (Mic RMS · Nhiễu nền · Loa WASAPI)"
            termHint="RMS"
            meta={
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 12 }}>
                <StatusDot tone="blue" label={`Mic ${formatFixed(latestMeter?.mic_rms, 4)}`} />
                <StatusDot tone="muted" label={`Nền ${formatFixed(latestMeter?.noise_floor, 4)}`} />
                <StatusDot tone="amber" label={`Loa ${formatFixed(latestMeter?.partner_rms, 4)}`} />
              </div>
            }
          />
          <div className="bento-card-body no-pad" style={{ display: 'flex', flexDirection: 'column' }}>
            <div style={{ flex: 1, minHeight: 165 }}>
              <AudioMeterCanvas samples={audioMeters} />
            </div>
            <div
              style={{
                flex: '0 0 auto',
                padding: '7px 14px',
                borderTop: '1px solid var(--border)',
                background: 'var(--bg-card)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                flexWrap: 'wrap',
                fontSize: 11.5,
              }}
            >
              <div style={{ display: 'inline-flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
                <StatusDot
                  tone={turnStateTone(data.currentTurnState)}
                  label={`TurnClassifier: ${turnStateLabel(data.currentTurnState)}`}
                />
                <span className="text-secondary">
                  <TermHint term="SNR" label="SNR" />{' '}
                  <strong className="mono text-primary">
                    {latestMeter ? `${formatFixed(latestMeter.snr_ratio, 2)}x` : '—'}
                  </strong>
                </span>
                <span className="text-secondary">
                  <TermHint term="Ducking" label="Ducking:" />{' '}
                  <strong className={latestMeter?.ducking_active ? 'text-amber' : 'text-secondary'}>
                    {latestMeter?.ducking_active ? 'Đang nhường loa' : 'Tắt'}
                  </strong>
                </span>
                <span className="text-secondary">
                  <TermHint term="WASAPI" label="Bơm im lặng:" />{' '}
                  <strong className={latestMeter?.wasapi_silence_injected ? 'text-blue' : 'text-secondary'}>
                    {latestMeter?.wasapi_silence_injected ? 'Đang bơm' : 'Không'}
                  </strong>
                </span>
              </div>
              <span className="text-muted mono">
                {data.audioDevice?.wasapi_device_name || 'Chưa nhận diện thiết bị loa'} (
                {data.audioDevice?.src_rate ? `${data.audioDevice.src_rate}Hz` : '—'})
              </span>
            </div>
          </div>
        </section>

        {/* Top Right (4 cols): Flat hairline-separated Engine Routing */}
        <section className="bento-card span-4" aria-label="Trạng thái động cơ STT và Dịch">
          <SectionHeader title="Động cơ STT & Định tuyến Dịch" termHint="STT" />
          <div className="bento-card-body">
            <div className="flat-section">
              <div className="flat-section-title">
                <span>Micro của bạn (User STT)</span>
                <StatusDot
                  tone={sttUser?.connected ? 'green' : sttUser?.connected === false ? 'red' : 'muted'}
                  label={sttUser?.connected ? 'Đang nối' : sttUser?.connected === false ? 'Ngắt kết nối' : 'Chờ phiên'}
                />
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', flexDirection: 'column', gap: 3 }}>
                <div>
                  Engine:{' '}
                  <strong className="text-primary">
                    {sttUser?.engine || data.sessionMeta?.stt_user_engine || 'Chưa khởi tạo'}
                  </strong>
                </div>
                <div>
                  Kết nối lại: <strong className="mono text-primary">{toFiniteNumber(sttUser?.reconnect_count) ?? 0}</strong> ·{' '}
                  <TermHint term="MTTR" label="MTTR:" /> <strong className="mono text-primary">{formatMs(sttUser?.mttr_ms)}</strong>
                </div>
                {sttUser?.degraded_reason && (
                  <div className="text-amber">Hạ cấp: {sttUser.degraded_reason}</div>
                )}
              </div>
            </div>

            <div className="flat-section">
              <div className="flat-section-title">
                <span>Loa đối phương (Partner STT)</span>
                <StatusDot
                  tone={sttPartner?.connected ? 'green' : sttPartner?.connected === false ? 'amber' : 'muted'}
                  label={sttPartner?.connected ? 'Đang nối' : sttPartner?.connected === false ? 'Ngắt kết nối' : 'Chờ phiên'}
                />
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                Engine:{' '}
                <strong className="text-primary">
                  {sttPartner?.engine || data.sessionMeta?.stt_partner_engine || 'Chưa khởi tạo'}
                </strong>
                {sttPartner?.degraded_reason && (
                  <div className="text-amber" style={{ marginTop: 2 }}>Hạ cấp: {sttPartner.degraded_reason}</div>
                )}
              </div>
            </div>

            <div className="flat-section">
              <div className="flat-section-title">
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <span>Định tuyến dịch Anh–Việt</span>
                  <TermHint term="EnViT5" />
                </span>
                <span className="mono text-muted" style={{ fontWeight: 400 }}>{totalTranslations} lượt</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', display: 'flex', justifyContent: 'space-between' }}>
                <span>Gemini: <strong className="mono text-primary">{geminiTr}</strong></span>
                <span>EnViT5: <strong className="mono text-amber">{envit5Tr}</strong></span>
                <span>Tỷ lệ: <strong className="mono text-primary">{formatPct(geminiShare, 0)}</strong></span>
              </div>
            </div>
          </div>
        </section>

        {/* Bottom Left (7 cols): 3-Tier Hotwords Table */}
        <HotwordsTable />

        {/* Bottom Right (5 cols): 3-Slot GPU KV-Cache & Llama Sidecar Telemetry */}
        <section className="bento-card span-5" aria-label="Hiệu năng 3 GPU Slot KV-Cache">
          <SectionHeader
            title="Hiệu năng 3 GPU Slot & Sidecar"
            termHint="KV"
            meta={
              <span className="mono">
                Prefill TB {formatMs(llmSummary.avgPrefillMs)} · {data.latestHealth?.gpu_backend || 'GPU'}
              </span>
            }
          />
          <div className="bento-card-body no-pad" style={{ display: 'flex', flexDirection: 'column' }}>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Slot</th>
                  <th>cache_n / prompt_n</th>
                  <th>KV Hit TB</th>
                  <th>
                    <TermHint term="TTFT" label="TTFT TB" />
                  </th>
                  <th>tok/s</th>
                  <th>Chạm trần / Hủy</th>
                </tr>
              </thead>
              <tbody>
                {llmSummary.slots.map((s) => {
                  const avgKv = s.kvHitCount > 0 ? s.kvHitSum / s.kvHitCount : null;
                  const avgTtft = s.ttftCount > 0 ? s.ttftSum / s.ttftCount : null;
                  const avgTps = s.tokPerSCount > 0 ? s.tokPerSSum / s.tokPerSCount : null;
                  return (
                    <tr key={s.slotId}>
                      <td className="mono">
                        <strong>Slot {s.slotId}</strong>
                        <div className="text-muted" style={{ fontSize: 10.5 }}>{s.runs} lượt</div>
                      </td>
                      <td className="mono">
                        {s.runs > 0 ? (
                          <>
                            <span className="text-green">{s.cacheN}</span> / {s.promptN}
                          </>
                        ) : (
                          '—'
                        )}
                      </td>
                      <td className="mono">
                        <strong className={avgKv === null ? 'text-muted' : avgKv >= 80 ? 'text-green' : 'text-amber'}>
                          {formatPct(avgKv, 1)}
                        </strong>
                      </td>
                      <td className="mono">{formatMs(avgTtft)}</td>
                      <td className="mono">{formatFixed(avgTps, 1)}</td>
                      <td className="mono text-secondary" style={{ fontSize: 11.5 }}>
                        {s.runs > 0 ? `limit ${s.stoppedLimitCount} · abort ${formatMs(s.abortMax)}` : '—'}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>

            {llmSummary.totalSlotRuns === 0 && (
              <div style={{ padding: '12px 14px', fontSize: 12, color: 'var(--text-muted)' }}>
                Chưa có lượt sinh nhánh GPU — số liệu KV-Cache, TTFT và tốc độ token/giây sẽ tự cập nhật khi có gợi ý.
              </div>
            )}

            <div
              style={{
                marginTop: 'auto',
                padding: '8px 14px',
                borderTop: '1px solid var(--border)',
                fontSize: 11.5,
                color: 'var(--text-secondary)',
                display: 'flex',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 8,
              }}
            >
              <span>Chế độ xóa Slot: <strong className="mono text-primary">{data.latestHealth?.erase_slots_mode || '—'}</strong></span>
              <span>Watchdog khởi động lại: <strong className="mono text-primary">{toFiniteNumber(data.latestHealth?.watchdog_restarts) ?? 0}</strong></span>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
