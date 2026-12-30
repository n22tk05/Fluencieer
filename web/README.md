# Fluencieer White-Box Web Inspector (`web/`)

Ứng dụng web cục bộ viết bằng **React 19 + TypeScript + Vite + Zustand + `@xyflow/react`**, kết nối trực tiếp tới EventBus của Local Server (`127.0.0.1:8766`) để **soi trắng toàn bộ hộp đen AI** theo thời gian thực hoặc phát lại (**Replay**) từ các tệp nhật ký `local-server/session_logs/*.jsonl` — tách biệt hoàn toàn để giữ Chrome Side Panel bên cạnh Google Meet luôn gọn sạch.

---

## 1. Bốn màn hình chính

| Màn hình | Thành phần chính | Nội dung hiển thị |
|---|---|---|
| **1. Live X-Ray** | `LiveXRayView`, `SegmentTimelineStrip`, `TurnTimeline`, `TurnDeepDive`, `LatencyWaterfall` | - **Timeline các đoạn:** Thanh tỷ lệ thời gian toàn phiên, đánh dấu khoảng nghỉ, số lần `Voice Lock`, số lần `Chained`, `AI Miss` và `Silence Gate`.<br>- **Dòng thời gian lượt nói:** Lọc theo *Tất cả / AI trượt / Im lặng / Đã ghim / Có nhánh loại*, hiển thị ngay **Prefix gửi vào AI** và chuỗi **Đã chọn nhánh (`voice.lock`)** trên từng thẻ lượt, kèm nút **Snapshot** 1-click.<br>- **Phân tích chuyên sâu lượt (4 tab):**<br>  1. *Luồng xử lý & Waterfall:* StageRouter, Pure Silence Gate, thác độ trễ E2E, **Chuỗi Prefix → Nhánh gợi ý → Chọn nhánh (`voice.lock`)** theo từng lần sinh, STT Raw ↔ Clean, **TurnClassifier DSP & Cổng quyết định** (kèm giải thích tiếng Việt *"Vì sao?"* cho từng chuyển trạng thái và chú thích rõ `DUCKING_ON/OFF`), bảng hậu xử lý Anti-Repeat / Clean-Cut / GlossTrie & Độ bám.<br>  2. *Prompt gốc & 3 GPU Slot:* Nguyên văn `Shared Head` + mã hash, trạng thái tái sử dụng KV-Cache, bảng số liệu thật (`cache_n`, `prompt_n`, `KV Hit %`, `TTFT`, `Decode`, `tok/s`) và 3 `Slot Tail`.<br>  3. *Subgraph & Facts:* Seed Node, bảng điểm `Cosine + BM25`, hàng xóm 1-hop (gồm cả nút rớt sàn `0.32`), FactItem vừa phủ và văn bản Subgraph bơm vào prompt.<br>  4. *JSON gốc:* Toàn bộ phong bì sự kiện JSON của lượt. |
| **2. Graph Studio** | `GraphStudioView`, `InteractiveGraph`, `GraphNodeCard`, `SanitizationDiff`, `ExternalApiFunnel` | Đồ thị tri thức tương tác (`@xyflow/react`) với 6 loại nút, Fact Sub-Graph, trạng thái phủ fact và thẻ biến động (`override` / `gap` / `final`); so sánh **Gemini Raw JSON ↔ Sanitized Graph**; phễu nạp tài liệu GitHub 16k ký tự. |
| **3. Telemetry Lab** | `TelemetryLabView`, `AudioMeterCanvas`, `HotwordsTable` | Biểu đồ sóng năng lượng micro (`RMS`, `Noise Floor`, `SNR`, `Partner RMS`, trạng thái Ducking), tình trạng kết nối STT / WASAPI và bảng thống kê tần suất trúng Hotwords / Deepgram Keyterms. |
| **4. Memory & Replay** | `MemoryReplayView`, `DigestDiff` | Ngân sách token 5 tầng KV-Cache, lịch sử đẩy lượt cũ (`Eviction`), so sánh **Running Digest Diff** trước/sau mỗi lần nén, và trình chọn/phát lại các tệp `.jsonl` đã ghi trong `local-server/session_logs/`. |

---

## 2. Khởi chạy & Cấu hình Proxy

```powershell
cd web
npm install

# Khởi chạy chế độ phát triển tại http://127.0.0.1:5173
npm run dev

# Kiểm tra kiểu TypeScript (không emit build)
npm run typecheck

# Xem trước bản preview tại http://127.0.0.1:4173
npm run preview
```

Trong [`vite.config.ts`](./vite.config.ts), mọi yêu cầu `/api` và `/ws` được proxy tự động tới Local Server Inspector tại **`127.0.0.1:8766`**:
- Khi Local Server đang chạy: Web Inspector tự kết nối **Live** qua WebSocket.
- Khi Local Server chưa bật hoặc muốn phân tích phiên cũ: chuyển sang **Memory & Replay** để nạp tệp `.jsonl`, hoặc xem phiên mẫu tích hợp sẵn (`src/data/demoSession.ts`).

---

## 3. Cấu trúc mã nguồn (`src/`)

```text
web/src/
├── App.tsx                       # Khung ứng dụng 4 tab + ErrorBoundary
├── main.tsx                      # Mount React 19
├── components/
│   ├── layout/                   # GlobalPulseBar (VRAM, KV Hit, Stage, kết nối Live/Replay)
│   ├── common/                   # SectionHeader, StatusDot, TermHint (tooltip từ điển), ErrorBoundary
│   ├── live/                     # LiveXRayView, SegmentTimelineStrip, TurnTimeline, TurnDeepDive, LatencyWaterfall
│   ├── graph/                    # GraphStudioView, InteractiveGraph, GraphNodeCard, SanitizationDiff, ExternalApiFunnel
│   ├── telemetry/                # TelemetryLabView, AudioMeterCanvas, HotwordsTable
│   └── memory/                   # MemoryReplayView, DigestDiff
├── store/
│   ├── useInspectorStore.ts      # Zustand store quản lý WS live, replay, chọn lượt & bookmark
│   └── reducer.ts                # Bộ tổng hợp luồng sự kiện 9 tầng thành TurnAggregate & DerivedInspectorData
├── types/
│   └── inspector.ts              # Hợp đồng TypeScript cho toàn bộ sự kiện & snapshot từ EventBus
├── utils/
│   ├── format.ts                 # Định dạng thời gian/điểm số + bộ giải thích tiếng Việt DSP & GateDecision
│   └── snapshotExport.ts         # Xuất 1-click Turn Snapshot để đối chiếu hoặc báo lỗi
├── data/
│   ├── glossary.ts               # Từ điển thuật ngữ tiếng Việt cho component TermHint
│   └── demoSession.ts            # Dữ liệu phiên mẫu khi chạy độc lập
└── styles/
    └── theme.css                 # Hệ thống giao diện Minimal Dark (Linear/Vercel style)
```
