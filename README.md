# Fluencieer

> **Hybrid Local–Cloud Real-Time Teleprompter for Google Meet**  
> Trợ lý nhắc câu nói thời gian thực gắn trên **Chrome MV3 Side Panel** cạnh Google Meet, kết hợp **Local GPU LLM (`Qwen2.5 3B Instruct Q4_K_M`)** sinh song song 1–3 câu gợi ý hoàn chỉnh theo ý định & ngữ cảnh **Hybrid RAG (`fastembed` ONNX + BM25)** cùng **User STT đa nguồn (`Deepgram Nova-3` | `faster-whisper` | `Gemini Live`)** — giữ toàn bộ tài liệu và ngữ cảnh cuộc họp trên `127.0.0.1`.

---

## Hướng dẫn cài đặt & khởi chạy chi tiết (Windows)

### Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10 / 11 64-bit (hỗ trợ Windows WASAPI Loopback thu âm thanh đối phương trực tiếp, không cần popup chia sẻ tab).
- **GPU:** NVIDIA hỗ trợ CUDA, tối thiểu **4 GB VRAM** (đã chạy thực tế `Qwen2.5 3B Q4_K_M` trên RTX 3050 4 GB).
- **Phần mềm nền:** **Python 3.11+** (khuyên dùng [`uv`](https://docs.astral.sh/uv/)), **Node.js 20+**, **Google Chrome `>= 116`**.
- **API Key (tùy theo backend STT chọn):**
  - `DEEPGRAM_API_KEY`: dùng cho `Deepgram Nova-3` Streaming WSS (khuyên dùng cho giọng Anh-Việt & dấu câu chuẩn).
  - `GEMINI_API_KEY`: dùng cho `Gemini Live STT` (nếu chọn `gemini`) và dịch tiếng Việt có ngữ cảnh (`Gemini Flash`).
  - *(Tùy chọn)* `GITHUB_TOKEN`: khi cần tải repo GitHub private ở bước chuẩn bị trước cuộc họp.

### Bước 1 — Clone mã nguồn & cài đặt môi trường (1 lần duy nhất)

Mở **Windows PowerShell**:

```powershell
git clone https://github.com/n22tk05/Fluencieer.git
cd Fluencieer

# 1. Cài đặt Local Server (Python 3.11+)
cd local-server
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"

# 2. Build Chrome Extension (Node.js 20+)
cd ..\chrome-extension
npm install
npm run build
```

> *(Nếu máy có sẵn `uv`, có thể thay 2 lệnh Python bằng `uv venv .venv --python 3.11` và `uv pip install --python .venv\Scripts\python.exe -e ".[dev]"` cho nhanh hơn.)*  
> *(Nếu muốn kích hoạt `.venv` trực tiếp trên PowerShell mà bị chặn Execution Policy, dùng: `(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\local-server\.venv\Scripts\Activate.ps1)`.)*

### Bước 2 — Nạp Chrome Extension vào trình duyệt

1. Mở Chrome → truy cập `chrome://extensions`.
2. Bật công tắc **Developer mode** (góc trên bên phải).
3. Bấm **Load unpacked** → chọn thư mục **`chrome-extension\dist`**.
4. Copy chuỗi **ID (32 ký tự)** của tiện ích vừa nạp.

### Bước 3 — Tạo file cấu hình `local-server/.env`

Copy file mẫu [`local-server/.env.example`](local-server/.env.example) thành `local-server/.env` và điền:

```env
# Khuyên dùng: khóa chặt Origin chỉ cho phép đúng Extension ID này kết nối WS
FLUENCIEER_EXTENSION_ID=<DAN_EXTENSION_ID_32_KY_TU>

# User STT backend: deepgram | whisper | gemini (mặc định: gemini)
FLUENCIEER_USER_STT=deepgram
DEEPGRAM_API_KEY=<DAN_DEEPGRAM_API_KEY_CUA_BAN>
# FLUENCIEER_DEEPGRAM_MODEL=nova-3

# Dịch tiếng Việt đối phương & fallback Gemini Live STT
GEMINI_API_KEY=<DAN_GEMINI_API_KEY_CUA_BAN>
# FLUENCIEER_GEMINI_STT_MODEL=gemini-3.5-transcribe-live

# Tùy chọn: dùng "whisper" để nhận diện giọng đối phương 100% offline trên CPU (mặc định: gemini)
# FLUENCIEER_OPPONENT_STT=gemini

# Tùy chọn: chuyển thư mục lưu model GGUF sang ổ đĩa khác nếu ổ C: ít dung lượng
# FLUENCIEER_MODEL_DIR=D:\Fluencieer\models
```

### Bước 4 — Chạy Local Server & dùng ngay trên Google Meet

```powershell
cd Fluencieer\local-server
.venv\Scripts\python.exe -m app.main
```

- **Lần chạy đầu tiên:** Server **tự động tải và xác thực SHA-256** toàn bộ tài nguyên cần thiết (`llama-server.exe`, DLL CUDA 12.4 và model `qwen2.5-3b-instruct-q4_k_m.gguf`, ~2.0 GB) vào `FLUENCIEER_MODEL_DIR` hoặc `%LOCALAPPDATA%\Fluencieer\` (hỗ trợ tải tiếp khi rớt mạng).
- **Trên Google Meet:**
  1. Mở một phòng **Google Meet** trên Chrome → bấm biểu tượng **Fluencieer** để mở **Side Panel** (tự động kết nối 0-click tới `127.0.0.1:8765`).
  2. Bấm **Cấp quyền Micro** (1 lần). Ở màn hình chuẩn bị, bạn có thể dán **link GitHub Repo** (`https://github.com/owner/repo`), `/issues`, `/commits`, `/issues/<n>`, `/pull/<n>` hoặc dán/tải tài liệu `.txt / .md` → bấm **Vào chế độ Live**.
  3. Giọng đối phương được thu qua **Windows WASAPI Loopback** (`Nghe: Bật/Tắt`, `Dịch VI: Bật/Tắt`).
  4. Khung script luôn bám theo **đúng giọng nói thật của bạn từ STT**. Mỗi lần ngừng nói, Side Panel hiển thị 1–3 **câu nói hoàn chỉnh** kèm thẻ nguồn RAG (`README`, `Commits · today`, `#4 Phase 6`, `Chi tiết`, `Bước tiếp` — rê chuột vào thẻ để xem trích đoạn gốc). Nhấn phím **`1 / 2 / 3`** hoặc **click chuột** để tô sáng câu bạn đang đọc.

### Xử lý sự cố thường gặp
- **PowerShell báo lỗi không chạy được `Activate.ps1`:** Chạy kèm `(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\local-server\.venv\Scripts\Activate.ps1)`.
- **Side Panel chưa nhận tab Meet sau khi reload Extension:** Bấm nút **Làm mới** ngay trên màn hình chuẩn bị (không cần F5 trang Meet).
- **Muốn tải trước model mà chưa bật server:** Chạy `.venv\Scripts\python.exe -m app.main --download-assets`.
- **Ổ C: hết dung lượng khi tải model:** Đặt `FLUENCIEER_MODEL_DIR=D:\Fluencieer\models` trong `local-server/.env`.

---

## 1. Tính năng hiện tại

- **Gợi ý câu nói hoàn chỉnh theo Ý định & Hybrid RAG (`Qwen2.5 3B Instruct Q4_K_M`):**
  - **Standalone Cue Cards (STT là nguồn sự thật duy nhất):** Khung script chỉ hiển thị đúng những gì bạn thực sự nói (không ghép đè, không lặp chữ, không tự lật nhánh sớm khi đang đọc).
  - **3-Slot Parallel Intent Branching:** Cả 3 slot GPU trên `llama-server` dùng chung **100% KV-cache head** (`Pinned Prefix <= 512t` + `Conversation so far:`). Mỗi slot nhận 1 chunk RAG khác nhau (`min_rel_score = 0.65`) hoặc tự phân bổ theo 3 ý định (**`Ý chính`** / **`Chi tiết`** / **`Bước tiếp`**), xuất **1 câu tiếng Anh ngắn hoàn chỉnh (8–18 từ)** qua `clean_complete_sentence()`.
  - **Minimal 2-Signal Hybrid RAG (`fastembed` ONNX `BAAI/bge-small-en-v1.5` + `BM25`):** Kết hợp `0.70 × ONNX cosine + 0.30 × BM25` + nhận diện mốc thời gian (`today`, `yesterday`, `last week`, `the last <noun>`) và số hiệu (`#4`, `phase-6`). Không hardcode luật theo lĩnh vực.
  - **Thẻ nguồn RAG minh bạch & Gloss tiếng Việt:** Mỗi nhánh hiển thị pill nguồn (rê chuột xem `source_snippet`) và tra cứu chú thích từ khóa **GlossTrie** cục bộ (`< 1 ms`, **143** mục).
  - **Hậu xử lý sạch:** Chặn rò rỉ CJK, meta-prompt, nhãn `Me:/Partner:`, dấu gạch ngang `—`, từ sở hữu cách/từ nối cụt, và khử trùng câu gần giống.
- **User STT đa nguồn (`FLUENCIEER_USER_STT=deepgram|whisper|gemini`):**
  - **`deepgram` (khuyên dùng):** `Deepgram Nova-3` Streaming WSS (`smart_format=true`, `punctuate=true`, `interim_results=true`, `endpointing=300`, boost tối đa 25 `keyterm` từ ngữ cảnh dự án, tự `KeepAlive` & reconnect).
  - **`whisper`:** `faster-whisper` chạy CPU INT8 (`small.en` mặc định, `0 MB VRAM`, 100% offline).
  - **`gemini`:** `GeminiLiveSttProxy` (`gemini-3.5-transcribe-live` Dual-Socket Make-Before-Break xoay vòng mỗi `8:45`).
  - Mic tắt `noiseSuppression` gắt (giữ `echoCancellation: true` + `autoGainControl: true`) để không cắt mất phụ âm cuối `/t/, /d/, /s/, /k/`.
- **Thu thập ngữ cảnh GitHub trước cuộc họp (`github_context.py`):**
  - Dán trực tiếp link repo gốc `https://github.com/owner/repo` để tải song song **`README`** (tự lọc bỏ mục cài đặt/bản quyền), **10 commit gần nhất**, và **danh sách Issue** kèm mốc thời gian tương đối (`today`, `yesterday`, `X days ago`).
  - Hỗ trợ cả link lẻ `/issues`, `/commits`, `/issues/<n>`, `/pull/<n>` và tự thay thế bản snapshot cũ cùng repo (`merge_github_notes()`).
- **Nghe đối phương & Dịch tiếng Việt có ngữ cảnh:**
  - Thu âm thanh tab Meet qua **Windows WASAPI Loopback** (`wasapi_loopback.py`), STT đối phương chọn qua `FLUENCIEER_OPPONENT_STT=gemini|whisper`, dịch tiếng Việt có ngữ cảnh qua `GeminiFlashTranslator` (`translator_gemini.py`).
  - Hiển thị gợi ý ngữ cảnh nhỏ (`ContextHint`) cạnh câu nói của đối phương khi câu hỏi khớp với Issue/Commit/tài liệu.
- **Bảo mật & vòng đời an toàn (`FR-13`, `FR-15`):**
  - `llama-server.exe` gắn **Win32 Job Object** (`KILL_ON_JOB_CLOSE`, 0 tiến trình zombie), khóa `--api-key` ngẫu nhiên 256-bit, watchdog `/health` tự phục hồi.
  - WebSocket chỉ mở trên `127.0.0.1`, kiểm tra chặt `Origin`, token phiên chỉ giữ trong RAM (`0` secret trong `chrome.storage.local`), `max_clients=1`.
  - Xóa sạch bộ đệm RAM (`0x00`), embedding vectors và 3 KV slot GPU khi kết thúc phiên.

---

## 2. Kiến trúc hệ thống (Hybrid Local–Cloud · Zero-Leak Boundary)

Sơ đồ tương tác HTML tự chứa (Minimal Dark) nằm trong `docs/diagrams/`:
- **Kiến trúc tổng thể:** [`docs/diagrams/fluencieer-architecture-overview.html`](docs/diagrams/fluencieer-architecture-overview.html)
- **Chi tiết phân tích âm thanh & sinh nhánh:** [`docs/diagrams/fluencieer-audio-branching-pipeline.html`](docs/diagrams/fluencieer-audio-branching-pipeline.html)

```mermaid
flowchart TB
    subgraph EXT["Chrome MV3 Extension (chrome-extension/)"]
        MEET["Google Meet Tab (content-meet.ts)"]
        SW["Stateless Service Worker (background.ts)"]
        AUD["AudioWorklet + 2-Tier VAD (audio-pipeline.ts)"]
        UI["Side Panel Surgical DOM (renderer.ts)"]
        WSC["Loopback WS Client (ws-client.ts)"]
    end

    subgraph LOCAL["Windows Local Server (local-server/ · 127.0.0.1)"]
        WSS["WS Server + Auth (ws_server.py · auth.py)"]
        COORD["Coordinator + Live Logs (main.py · runtime_log.py)"]
        USTT["User STT Router (user_stt.py)"]
        OPP["WASAPI Loopback + Opp STT (wasapi_loopback.py · opponent_stt.py)"]
        CTX["Pinned Prefix + 2-Signal Hybrid RAG (context_manager.py · doc_retriever.py)"]
        GLOSS["EN-VI Collocation Trie (gloss_trie.py)"]
        ENG["3-Slot Intent BranchEngine (branch_engine.py · clean_cut.py)"]
        GPU["llama-server.exe · Qwen2.5 3B Q4_K_M"]
    end

    subgraph CLOUD["External Egress Allowlist"]
        STT["Deepgram Nova-3 / Gemini Live (User PCM16 Only)"]
        TR["Gemini Flash (Opponent VI Translation)"]
        GH["GitHub REST API (1x Pre-Meeting Prep)"]
    end

    MEET <-->|"MEET_STATE · CAPTION · KEY_RELAY"| SW
    SW <-->|"BRANCHES_VISIBLE · VAD_SPEECH"| UI
    AUD -->|"16kHz PCM16 + Pause Trigger"| WSC
    UI <-->|"stt.delta · branch.result"| WSC

    WSC <==>|"ws://127.0.0.1:8765"| WSS
    WSS <--> COORD
    COORD <--> USTT
    COORD <--> OPP
    COORD <--> CTX
    COORD <--> GLOSS
    COORD <--> ENG
    ENG <-->|"HTTP Keep-Alive + SSE"| GPU
    USTT <-->|"User Audio Only"| STT
    OPP -.->|"EN -> VI"| TR
    COORD -.->|"README + Commits + Issues"| GH
```

> **Cam kết ranh giới dữ liệu (`0 byte` rò rỉ):** Tài liệu `.txt/.md`, ghi chú cuộc họp, nội dung GitHub đã tải, ngữ cảnh LLM và bộ sinh nhánh **không bao giờ rời `127.0.0.1`**.

---

## 3. Cấu trúc thư mục

```text
.
├── local-server/                 # Python 3.11+ asyncio Local Server
│   ├── app/
│   │   ├── main.py               # Điều phối WS, STT, Context, BranchEngine & CLI
│   │   ├── config.py             # Giải quyết đường dẫn asset & tự đọc local-server/.env
│   │   ├── auth.py               # Crockford Base32 6 ký tự, token 256-bit, Origin check
│   │   ├── sidecar.py            # Win32 Job Object, llama-server.exe, watchdog /health
│   │   ├── ws_server.py          # Loopback WS server (127.0.0.1, 1s auth, max_clients=1)
│   │   ├── user_stt.py           # Router User STT (Deepgram Nova-3 | Whisper | Gemini)
│   │   ├── gemini_stt.py         # Dual-Socket Make-Before-Break Gemini Live STT proxy
│   │   ├── opponent_stt.py       # STT giọng đối phương (Gemini Live / faster-whisper CPU)
│   │   ├── wasapi_loopback.py    # Thu âm thanh tab Meet qua Windows WASAPI Loopback
│   │   ├── translator_gemini.py  # Dịch tiếng Việt đối phương có ngữ cảnh (Gemini Flash)
│   │   ├── github_context.py     # Tải README + 10 commits + Issues (dedup & mốc thời gian)
│   │   ├── doc_retriever.py      # 2-Signal Hybrid RAG (fastembed ONNX + BM25 + temporal)
│   │   ├── semantic_embedder.py  # Singleton CPU ONNX embedder (BAAI/bge-small-en-v1.5)
│   │   ├── context_manager.py    # Pinned Prefix (<=512) + per-slot Intent/RAG prompts
│   │   ├── branch_engine.py      # 3-slot parallel intent decoding & SSE streaming
│   │   ├── clean_cut.py          # Làm sạch câu hoàn chỉnh, chặn CJK/meta/trùng lặp
│   │   ├── vocab_extractor.py    # Trích xuất từ vựng TF-IDF cục bộ
│   │   ├── gloss_trie.py         # Trie collocation EN->VI (<1ms, 143 mục)
│   │   ├── alignment.py          # Theo dõi turn_epoch & aligner
│   │   ├── session_recorder.py   # Tự lưu transcript phiên (session-*.txt)
│   │   ├── downloader.py         # Tải model HTTP Range resumable + SHA-256 + Zip-Slip guard
│   │   ├── diagnostics.py        # Ring buffer chỉ lưu số liệu (không lưu text/audio)
│   │   ├── runtime_log.py        # Log thời gian thực có timestamp & độ trễ ms
│   │   ├── tray.py               # System Tray (pystray)
│   │   └── cli.py                # CLI phụ trợ (--print-config, --check-assets, ...)
│   ├── assets/                   # model_manifest.json, en_vi_gloss_core.json
│   ├── scripts/                  # demo_voice_cut.py, soak_monitor.py, eval_translation_context.py
│   ├── tests/                    # Bộ kiểm thử thuần Python (run_all.py + 6 file test lõi)
│   ├── .env.example              # Mẫu biến môi trường (copy sang local-server/.env)
│   └── pyproject.toml
├── chrome-extension/             # Chrome MV3 Extension (Vanilla TypeScript + esbuild)
│   ├── manifest.json
│   ├── esbuild.config.mjs
│   ├── public/                   # sidepanel.html, permissions.html
│   └── src/
│       ├── shared/protocol.ts    # Hợp đồng IPC & WS dùng chung
│       ├── background/           # Service Worker gắn tab Meet (chrome.storage.session)
│       ├── content/              # Scoped ARIA observer Google Meet + relay phím 1/2/3
│       ├── worklet/              # AudioWorklet resample 16 kHz PCM16 (20ms)
│       ├── permissions/          # Trang cấp quyền Micro một lần
│       └── sidepanel/            # audio-pipeline, history, main, prep-controls, renderer, script-utils, sidepanel.css, state-store, ws-client
└── docs/diagrams/                # Sơ đồ kiến trúc HTML/SVG (diagram-design, Minimal Dark)
```

---

## 4. Kiểm thử, Benchmark & Soak Test

Bộ test trong `local-server/tests/` được viết bằng **Python thuần** (in trực tiếp log thực thi):

```powershell
cd local-server

# Chạy toàn bộ 6 file test lõi
.venv\Scripts\python.exe tests/run_all.py

# Hoặc chạy từng nhóm cụ thể
.venv\Scripts\python.exe tests/test_branch_engine.py
.venv\Scripts\python.exe tests/test_semantic_retrieval.py
.venv\Scripts\python.exe tests/test_gemini_stt_and_alignment.py
.venv\Scripts\python.exe tests/test_github_context.py
.venv\Scripts\python.exe tests/test_context_and_vocab.py
.venv\Scripts\python.exe tests/test_gloss_and_clean_cut.py

# Kiểm tra cấu hình & asset
.venv\Scripts\python.exe -m app.main --print-config
.venv\Scripts\python.exe -m app.main --check-assets
```

---

## 5. Lộ trình phát triển (Roadmap)

| Phase | Milestone | Nội dung chính | Trạng thái |
|---|---|---|---|
| **Phase 1** | M1 | Local Server Core, Win32 Job Object sidecar, Loopback WS Auth, Resumable SHA-256 Downloader | Hoàn thành |
| **Phase 2** | M1 | 3-Slot Branch Engine, Sliding Window, Gloss Trie 143 từ | Hoàn thành |
| **Phase 3** | M1 | Chrome MV3 Extension (Vanilla TS + esbuild), ARIA Meet Observer, AudioWorklet + Hybrid VAD | Hoàn thành |
| **Phase 4** | M2 | WASAPI Loopback, User STT đa nguồn (`Deepgram Nova-3` / `Whisper` / `Gemini`), dịch VI có ngữ cảnh | Hoàn thành |
| **Phase 5** | M2 | GitHub Prep Fetcher (README + 10 Commits + Issues), 2-Signal Hybrid RAG (`fastembed` ONNX + BM25), Standalone Cue Cards | Hoàn thành |
| **Phase 6** | M2 | Nâng cấp `Qwen2.5 3B Q4_K_M`, System Tray, OS Keychain (`keyring`) & Soak Test 60 phút (`soak_monitor.py`) | Đang thực hiện |

---

## 6. Bản quyền

Dự án được phát triển và phân phối nội bộ bởi nhóm **Fluencieer**.
