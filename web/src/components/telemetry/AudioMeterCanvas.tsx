import React, { useEffect, useRef } from 'react';
import type { AudioMeterSample } from '../../types/inspector';

interface AudioMeterCanvasProps {
  samples: AudioMeterSample[];
}

export const AudioMeterCanvas: React.FC<AudioMeterCanvasProps> = ({ samples }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const wrapRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const wrap = wrapRef.current;
    if (!canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const width = Math.max(300, wrap.clientWidth);
    const height = Math.max(150, wrap.clientHeight);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Calm neutral charcoal background
    ctx.fillStyle = '#0e0e11';
    ctx.fillRect(0, 0, width, height);

    const padLeft = 42;
    const padRight = 12;
    const padTop = 14;
    const padBottom = 26;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    let maxVal = 0.08;
    for (const s of samples) {
      const m = Number.isFinite(s.mic_rms) ? s.mic_rms : 0;
      const p = Number.isFinite(s.partner_rms) ? s.partner_rms : 0;
      const n = Number.isFinite(s.noise_floor) ? s.noise_floor : 0;
      if (m > maxVal) maxVal = m;
      if (p > maxVal) maxVal = p;
      if (n > maxVal) maxVal = n;
    }
    maxVal = Math.min(1.0, maxVal * 1.15);

    const toY = (v: number) => padTop + plotH - Math.min(1, Math.max(0, v / maxVal)) * plotH;

    // Subtle hairline grid
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.055)';
    ctx.lineWidth = 1;
    ctx.font = '10px JetBrains Mono, Consolas, monospace';
    ctx.fillStyle = '#60606b';
    for (let i = 0; i <= 4; i += 1) {
      const y = padTop + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(width - padRight, y);
      ctx.stroke();
      const labelVal = maxVal * (1 - i / 4);
      ctx.fillText(labelVal.toFixed(3), 5, y + 3);
    }

    if (samples.length === 0) {
      ctx.fillStyle = '#9494a0';
      ctx.font = '12px Inter, Segoe UI, sans-serif';
      ctx.fillText(
        'Chưa có tín hiệu âm thanh — đang chờ phiên hoạt động (~4–5 Hz)',
        padLeft + 16,
        padTop + plotH / 2,
      );
      return;
    }

    const count = Math.max(samples.length, 2);
    const stepX = plotW / (count - 1);

    // Restrained Ducking & Silence Injection indicators
    samples.forEach((s, idx) => {
      const x = padLeft + idx * stepX;
      if (s.ducking_active) {
        ctx.fillStyle = 'rgba(217, 160, 91, 0.09)';
        ctx.fillRect(x - stepX / 2, padTop, Math.max(2, stepX), plotH);
      }
      if (s.wasapi_silence_injected) {
        ctx.fillStyle = 'rgba(122, 162, 247, 0.35)';
        ctx.fillRect(x - 1, padTop, 2, 5);
      }
    });

    const drawLine = (
      getter: (s: AudioMeterSample) => number,
      color: string,
      lineWidth: number,
      dashed = false,
    ) => {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.beginPath();
      samples.forEach((s, idx) => {
        const x = padLeft + idx * stepX;
        const y = toY(getter(s));
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
    };

    // Partner RMS (WASAPI) - muted amber
    drawLine((s) => s.partner_rms, '#d9a05b', 1.5);
    // Noise Floor - subtle dashed neutral
    drawLine((s) => s.noise_floor, '#6e6e7a', 1.1, true);
    // Mic RMS - calm muted blue
    drawLine((s) => s.mic_rms, '#7aa2f7', 1.8);

    // TurnClassifier State Ribbon at bottom
    const ribbonY = height - 15;
    const ribbonH = 6;
    samples.forEach((s, idx) => {
      const x = padLeft + idx * stepX;
      let fill = '#222228';
      if (s.turn_state === 'SPEAKING') fill = '#7aa2f7';
      else if (s.turn_state === 'THINKING_PAUSE') fill = '#d9a05b';
      else if (s.turn_state === 'TURN_END') fill = '#5fb878';
      ctx.fillStyle = fill;
      ctx.fillRect(x, ribbonY, Math.ceil(stepX) + 1, ribbonH);
    });

    ctx.fillStyle = '#60606b';
    ctx.font = '10px Inter, Segoe UI, sans-serif';
    ctx.fillText('Lượt', 6, ribbonY + 6);
  }, [samples]);

  return (
    <div ref={wrapRef} style={{ width: '100%', height: '100%', minHeight: 170, position: 'relative' }}>
      <canvas ref={canvasRef} style={{ display: 'block', width: '100%', height: '100%' }} />
    </div>
  );
};
