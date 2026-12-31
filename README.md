# Fluencieer

> **Hybrid Local–Cloud Real-Time Teleprompter for Google Meet**  
> Trợ lý nhắc câu nói tiếng Anh thời gian thực gắn trên **Chrome MV3 Side Panel** cạnh Google Meet, kết hợp **Local GPU LLM (`Qwen2.5-3B-Instruct Q4_K_M`)**, **1-Hop Knowledge GraphRAG (`fastembed` ONNX + BM25)**, **5-Tier KV-Cache**, **Phonetic Voice-Lock Chaining** và **White-Box Web Inspector** — giữ toàn bộ tài liệu, bộ nhớ hội thoại và suy luận sinh nhánh cục bộ trên `127.0.0.1`.

---

## Mục lục nhanh theo thư mục

| Thư mục | Vai trò | Tài liệu chi tiết |
|---|---|---|
| [`local-server/`](./local-server/) | Máy chủ Python 3.11+ AsyncIO (`llama-server` CUDA, GraphRAG, STT, TurnClassifier, EventBus) | [local-server/README.md](./local-server/README.md) |
| [`chrome-extension/`](./chrome-extension/) | Tiện ích Chrome MV3 Side Panel (AudioWorklet 16 kHz, Zero-Jump UI, Voice-Lock) | [chrome-extension/README.md](./chrome-extension/README.md) |
| [`web/`](./web/) | White-Box Web Inspector (React 19 + `@xyflow/react`) soi trực tiếp & phát lại JSONL | [web/README.md](./web/README.md) |
| [`docs/`](./docs/) | Tài liệu cơ chế chi tiết, sơ đồ HTML/SVG tương tác và mẫu nội dung đề tài | [docs/README.md](./docs/README.md) |

---

## 1. Kiến trúc tổng thể (3 thành phần · Zero-Leak Boundary)

Fluencieer vận hành theo mô hình **Voice-to-Visual Teleprompter**: **`Streaming STT + DSP Endpointing → 1-Hop GraphRAG + Local 3-Slot LLM → Visual Cue Cards`**. Toàn bộ tài liệu cuộc họp, đồ thị tri thức, bộ nhớ hội thoại và câu gợi ý ở lại 100% trên `127.0.0.1`.

```mermaid
flowchart TB
    subgraph EXT["1. Chrome MV3 Extension (chrome-extension/)"]
        MEET["Google Meet Tab (content-meet.ts)"]
        SW["Service Worker (background.ts)"]
        AUD["AudioWorklet 16 kHz PCM16 (audio-pipeline.ts)"]
        UI["Side Panel Zero-Jump UI (renderer.ts)"]
        WSC["Loopback WS Client (ws-client.ts)"]
    end

    subgraph LOCAL["2. Windows Local Server (local-server/ · 127.0.0.1)"]
        WSS["WS Hub + Auth (:8765 · app/core/)"]
        STT_MOD["User STT + WASAPI Loopback + TurnClassifier + StageRouter (app/stt/)"]
        KG["Knowledge Graph + Fact Sub-Graph + 1-Hop GraphRAG (app/knowledge/)"]
        MEM["5-Tier KV-Cache + Running Digest (app/memory/)"]
        LLM["3-Slot BranchEngine + Clean-Cut + GlossTrie (app/llm/)"]
        GPU["llama-server.exe · Qwen2.5-3B Q4_K_M (:8081)"]
        BUS["EventBus + JSONL Logger + Inspector API (:8766)"]
    end

    subgraph WEB["3. White-Box Web Inspector (web/)"]
        INS["React 19 + Zustand + @xyflow/react (:5173 → :8766)"]
    end

    subgraph CLOUD["External Egress Allowlist"]
        CSTT["Gemini Live / Deepgram Nova-3 (User Audio Only)"]
        CTR["Gemini Flash-Lite (Graph Extract & VI Subtitles)"]
        GH["GitHub REST API (Pre-Meeting Prep)"]
    end

    MEET <-->|"MEET_STATE · KEY_RELAY"| SW
    SW <-->|"SIDE_PANEL IPC"| UI
    AUD -->|"PCM16 16 kHz"| WSC
    UI <-->|"stt.delta · branch.result · voice.lock"| WSC
    WSC <==>|"ws://127.0.0.1:8765"| WSS

    WSS <--> STT_MOD
    STT_MOD <--> KG
    KG <--> MEM
    MEM <--> LLM
    LLM <-->|"HTTP Keep-Alive + SSE (:8081)"| GPU
    WSS -.->|"9-Layer Telemetry"| BUS
    BUS <==>|"HTTP / WS (:8766)"| INS

    STT_MOD <-->|"Audio Only"| CSTT
    KG -.->|"1x Pre-meeting"| CTR
    LLM -.->|"Async VI Subtitles"| CTR
    KG -.->|"Optional Repo Fetch"| GH
```

### Ranh giới dữ liệu & bảo mật (`FR-13`, `FR-15`)
- **Loopback-only:** Tất cả cổng cục bộ (`:8765`, `:8081`, `:8766`) chỉ bind trên `127.0.0.1`, kiểm tra chặt `Origin` của Chrome Extension, `max_clients=1`, khóa `--api-key` 256-bit cho `llama-server`.
- **Zero-Retention (`FR-15`):** Dữ liệu văn bản nhạy cảm lưu trong `bytearray`; khi kết thúc phiên, hệ thống ghi đè `0x00`, xóa ma trận embedding và ghi đè dummy lên 3 KV-slot GPU.
- **OS Keychain:** API key BYOK (`GEMINI_API_KEY`) gửi từ Side Panel qua loopback được lưu trong **Windows Credential Manager** (`keyring`), không lưu secret vào `chrome.storage.local`.
- **Win32 Job Object:** `llama-server.exe` gắn `KILL_ON_JOB_CLOSE`, đảm bảo 0 tiến trình zombie khi đóng server.

---

## 2. Tính năng & Cơ chế lõi hiện tại

- **Thu âm 2 chiều, STT đa nguồn & Điều khiển lượt nói (`app/stt/`):**
  - **User STT:** `Gemini Live` (mặc định, nạp tới `1.000` grounded hotwords), `Deepgram Nova-3` (tới `25` keyterms), hoặc `faster-whisper` (CPU INT8, 100% offline).
  - **Partner STT:** Thu trực tiếp loa Google Meet qua **Windows WASAPI Loopback** (không cần cáp ảo), tự động bật **Echo Ducking (`1.25s`)** khi micro bạn có tiếng để tránh giọng bạn dội ngược thành lời đối phương.
  - **Hybrid Heuristic TurnClassifier (0 MB VRAM, CPU-only):** Bộ lọc thông cao `100 Hz` bậc 2 + `noise_floor` thích nghi + phân tích đuôi câu (`clause_complete`, `filler`, `connector`, `repetition`) tách rõ `SPEAKING` → `THINKING_PAUSE (~900ms)` → `TURN_END (1.5s / 3.5s)` và bỏ qua `backchannel` ngắn của đối phương.
  - **4-Stage Auto-Router (`< 1ms` CPU):** Tự động nhận diện 4 giai đoạn cuộc họp (`present`, `qa`, `negotiate`, `close`) và đổi bộ nhãn 3 nhánh gợi ý tương ứng mà không cần bấm tay.
- **Đồ thị Tri thức 2 Chặng & 1-Hop GraphRAG (`app/knowledge/`):**
  - Trích xuất 6 loại nút phổ quát (`subject`, `problem`, `mechanism`, `evidence`, `boundary`, `action`), 7 loại cạnh quan hệ và **Fact Sub-Graph** (`elaborates`, `proves`, `contrasts_with`, `leads_to`).
  - Truy xuất **1-Hop GraphRAG** trong `5–8ms` CPU (`0.70 × ONNX BAAI/bge-small-en-v1.5 + 0.30 × BM25` + lần theo liên kết Fact vừa phủ).
  - **Live Graph Delta:** Cập nhật biến động tri thức (`override`, `gap`, `final`) chạy nền và chỉ gộp tại `TURN_END` để không phá KV-cache giữa lượt.
  - **Pure Silence Gate:** Chủ động giữ im lặng (`0 nhánh`) khi cuộc nói chuyện đi ra ngoài tài liệu đã nạp thay vì bịa thông tin.
- **5-Tier KV-Cache & 3-Slot GPU Qwen2.5-3B (`app/memory/`, `app/llm/`):**
  - `llama-server` chạy `Qwen2.5-3B-Instruct Q4_K_M` với `-c 6144 -np 3 --kv-unified --no-cache-idle-slots` trong trần **2.800 MB VRAM** (chạy mượt trên GPU 4 GB).
  - 3 slot dùng chung 100% byte-identical `shared_head` (Tier 0–3), chỉ thay đổi Tier 4 (~45–75 token/slot) → đạt **80–96% KV-cache hit**, **TTFT 42–150ms**.
  - Dịch phụ đề tiếng Việt cho cả 3 nhánh trong **1 lệnh Gemini Flash-Lite bất đồng bộ** (`0ms` trễ thêm lên nhánh tiếng Anh) + chú giải thuật ngữ cục bộ **GlossTrie (`< 1ms`)**.
- **Zero-Jump Side Panel & Voice-Lock Chaining (`chrome-extension/`):**
  - Khung script cố định 2 dòng không gây rung/nhảy thẻ gợi ý khi STT cập nhật interim.
  - **Phonetic Voice-Lock** (chịu giọng Anh–Việt, ngưỡng `0.78`, margin `0.15`): tự động khóa nhánh bạn bắt đầu đọc, làm mờ từng từ đã đọc đơn điệu, và âm thầm sinh sẵn 3 nhánh nối tiếp (**chaining ~0.8–1.0s**) để đẩy lên trong `0ms` khi bạn đọc xong.
- **White-Box Web Inspector (`web/`):**
  - 4 màn hình soi trắng: **Live X-Ray** (Segment Timeline Strip, chuỗi `spoken_prefix` + `voice.lock` từng lượt, Waterfall độ trễ, giải thích tiếng Việt "Vì sao?" cho mọi chuyển trạng thái DSP & cổng Ducking, Prompt & 3-Slot KV-Cache), **Graph Studio** (đồ thị tương tác `@xyflow/react` + Gemini Raw vs Sanitized Diff), **Telemetry Lab** (Audio Meter, Hotwords, STT health), **Memory & Replay** (Token Budget 5 tầng, Running Digest Diff, phát lại tệp `.jsonl`).

---

## 3. Cài đặt & Khởi chạy nhanh (Windows)

### Yêu cầu hệ thống
- **OS:** Windows 10 / 11 64-bit (cần cho Windows WASAPI Loopback).
- **GPU:** NVIDIA CUDA tối thiểu **4 GB VRAM** (đã kiểm chứng trên RTX 3050 4 GB).
- **Runtime:** **Python 3.11+**, **Node.js 20+**, **Google Chrome `>= 116`**.
- **API Keys:** `GEMINI_API_KEY` (mặc định cho Gemini Live STT, trích xuất Graph, dịch VI) và/hoặc `DEEPGRAM_API_KEY` (nếu chọn `FLUENCIEER_USER_STT=deepgram`).

### Bước 1 — Cài đặt 3 thành phần (1 lần duy nhất)

```powershell
git clone https://github.com/n22tk05/Fluencieer.git
cd Fluencieer

# 1. Local Server (Python 3.11+)
cd local-server
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"

# 2. Chrome Extension
cd ..\chrome-extension
npm install
npm run build

# 3. White-Box Web Inspector (tùy chọn để soi trắng & replay)
cd ..\web
npm install
```

### Bước 2 — Nạp Chrome Extension & Cấu hình `.env`

1. Mở `chrome://extensions` → bật **Developer mode** → **Load unpacked** → chọn thư mục **`chrome-extension\dist`** → copy **Extension ID (32 ký tự)**.
2. Copy [`local-server/.env.example`](./local-server/.env.example) thành `local-server/.env` và điền tối thiểu `FLUENCIEER_EXTENSION_ID` cùng API key (`GEMINI_API_KEY` và/hoặc `DEEPGRAM_API_KEY`). Xem bảng biến môi trường đầy đủ tại [local-server/README.md](./local-server/README.md).

### Bước 3 — Khởi chạy hệ thống

```powershell
# Terminal 1 — Chạy Local Server (tự tải & xác thực SHA-256 llama-server + Qwen2.5-3B ở lần đầu)
cd Fluencieer\local-server
.venv\Scripts\python.exe -m app.main

# Terminal 2 (tùy chọn) — Chạy White-Box Web Inspector tại http://127.0.0.1:5173
cd Fluencieer\web
npm run dev
```

Mở **Google Meet** trên Chrome → bấm biểu tượng **Fluencieer** mở Side Panel → cấp quyền Micro (1 lần) → nạp tài liệu đề tài (`.md`/`.txt`, dán ghi chú hoặc link GitHub repo) → bấm **Vào chế độ Live**.

---

## 4. Cấu trúc kho mã nguồn

```text
.
├── local-server/                 # Python 3.11+ AsyncIO Server (:8765 WS, :8081 LLM, :8766 Inspector)
│   ├── app/
│   │   ├── main.py               # Điều phối phiên live, audio, GraphRAG, chaining & CLI
│   │   ├── cli.py / tray.py      # Lệnh kiểm tra cấu hình/asset & System Tray (pystray)
│   │   ├── core/                 # auth, config, ws_server, event_bus, inspector_server, session_recorder, runtime_log, diagnostics
│   │   ├── knowledge/            # knowledge_graph, graph_retriever, doc_retriever, semantic_embedder, github_context, vocab_extractor
│   │   ├── llm/                  # branch_engine, clean_cut, sidecar, gloss_trie, translator_gemini, downloader
│   │   ├── memory/               # context_manager (5-Tier KV-Cache), running_digest (Live Graph Delta)
│   │   └── stt/                  # user_stt, gemini_stt, opponent_stt, wasapi_loopback, turn_classifier, alignment, stage_router
│   ├── assets/                   # model_manifest.json, en_vi_gloss_core.json
│   ├── scripts/                  # Soak test, demo voice-cut & benchmark dịch thuật
│   ├── tests/                    # Bộ test thuần Python (run_all.py + 11 module test)
│   └── README.md
├── chrome-extension/             # Chrome MV3 Side Panel (Vanilla TypeScript + esbuild)
│   ├── public/                   # sidepanel.html, permissions.html
│   ├── src/                      # background/, content/, worklet/, permissions/, shared/, sidepanel/
│   └── README.md
├── web/                          # White-Box Web Inspector (React 19 + Vite + Zustand + @xyflow/react)
│   ├── src/                      # components/{live,graph,telemetry,memory,layout,common}, store/, types/, utils/, data/, styles/
│   └── README.md
└── docs/                         # Tài liệu kỹ thuật, sơ đồ HTML/SVG tương tác & mẫu nội dung đề tài
    ├── FEATURES-AND-MECHANISMS.md
    ├── fluencieer-architecture-diagram.html
    ├── fluencieer-pipeline-detail-diagram.html
    ├── topic-fluencieer-demo.md
    └── README.md
```

---

## 5. Kiểm thử & Xác minh

```powershell
# Local Server — chạy toàn bộ 11 bộ test lõi
cd local-server
.venv\Scripts\python.exe tests/run_all.py

# Kiểm tra cấu hình & asset model
.venv\Scripts\python.exe -m app.main --print-config
.venv\Scripts\python.exe -m app.main --check-assets

# Chrome Extension — kiểm tra kiểu TypeScript
cd ..\chrome-extension
npm run typecheck

# White-Box Web Inspector — kiểm tra kiểu TypeScript
cd ..\web
npm run typecheck
```

---

## 6. Tài liệu & Sơ đồ chuyên sâu

- **Toàn bộ tính năng & cơ chế mã nguồn:** [`docs/FEATURES-AND-MECHANISMS.md`](./docs/FEATURES-AND-MECHANISMS.md)
- **Sơ đồ kiến trúc tổng thể (HTML tương tác):** [`docs/fluencieer-architecture-diagram.html`](./docs/fluencieer-architecture-diagram.html)
- **Sơ đồ chi tiết Pipeline + 5-Tier KV-Cache (HTML tương tác):** [`docs/fluencieer-pipeline-detail-diagram.html`](./docs/fluencieer-pipeline-detail-diagram.html)

---

## 7. Bản quyền

Dự án được phát hành theo giấy phép **MIT License** — xem chi tiết tại [`LICENSE`](./LICENSE). Copyright © 2026 `n22tk05`.
