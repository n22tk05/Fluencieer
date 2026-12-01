# Fluencieer

> **Hybrid Local–Cloud Real-Time Branching Teleprompter for Google Meet**  
> Trợ lý nhắc chữ phân nhánh thời gian thực gắn trên **Chrome MV3 Side Panel** cạnh Google Meet, kết hợp **Local GPU LLM (`Qwen2.5 1.5B`)** sinh 1–3 nhánh tiếp nối trong ~103 ms và **Gemini Live STT** (Dual-Socket) để duy trì mạch phát biểu tiếng Anh trôi chảy mà không làm lộ tài liệu hay ngữ cảnh cuộc họp ra ngoài máy tính.

---

## Hướng dẫn cài đặt & khởi chạy chi tiết (Windows)

### Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10 / 11 64-bit (hỗ trợ Windows WASAPI Loopback để nghe âm thanh đối phương không cần popup chia sẻ tab).
- **GPU:** NVIDIA hỗ trợ CUDA, tối thiểu **4 GB VRAM** (đã xác minh thực tế trên RTX 3050 4 GB dùng ~1.1 GB VRAM).
- **Phần mềm nền:** **Python 3.11+** (khuyên dùng [`uv`](https://docs.astral.sh/uv/)), **Node.js 20+**, **Google Chrome `>= 116`**.
- **API Key:** `GEMINI_API_KEY` (Google AI Studio) cho Gemini Live STT & dịch tiếng Việt có ngữ cảnh (có thể bỏ trống nếu chỉ chạy Local LLM ở chế độ giới hạn).

### Bước 1 — Clone mã nguồn & cài đặt môi trường Python (Local Server)

Mở **Windows PowerShell** tại thư mục dự án:

```powershell
git clone https://github.com/n22tk05/Fluencieer.git
cd Fluencieer\local-server

# Tạo môi trường ảo Python 3.11+ (dùng uv hoặc python -m venv)
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

> **Lưu ý khi kích hoạt `.venv` trên PowerShell:** Nếu Windows chặn chạy `Activate.ps1` do Execution Policy, dùng lệnh cấp quyền tạm cho phiên hiện tại:
> ```powershell
> (Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& .\local-server\.venv\Scripts\Activate.ps1)
> ```
> *(Nếu bạn chạy bằng môi trường `sandbox-test\.venv`, thay đường dẫn thành `.\sandbox-test\.venv\Scripts\Activate.ps1`.)*

### Bước 2 — Kiểm tra / tải model GPU cục bộ (`Qwen2.5 1.5B` + `llama-server.exe`)

```powershell
cd local-server
.venv\Scripts\python.exe -m app.main --check-assets
```
- Nếu máy đã có sẵn `sandbox-test/` chứa `llama-server.exe` và `qwen2.5-1.5b-instruct-q4_k_m.gguf`, server sẽ **tự động nhận diện** mà không tải lại.
- Nếu chưa có, ứng dụng sẽ tự động tải về `%LOCALAPPDATA%\Fluencieer\` (hỗ trợ resume HTTP Range & kiểm tra mã băm SHA-256).

### Bước 3 — Build và nạp Chrome Extension (MV3)

```powershell
cd chrome-extension
npm install
npm run typecheck
npm run build
```

1. Mở trình duyệt Chrome, truy cập `chrome://extensions`.
2. Bật công tắc **Developer mode** (góc trên bên phải).
3. Bấm **Load unpacked** → chọn thư mục **`chrome-extension\dist`**.
4. Copy chuỗi **ID (32 ký tự)** của tiện ích vừa nạp (để điền vào `.env` ở Bước 4).

### Bước 4 — Cấu hình biến môi trường (`local-server/.env`)

Copy file mẫu [`local-server/.env.example`](local-server/.env.example) thành `local-server/.env` (file này đã được `.gitignore` bảo vệ) và điền thông tin:

```env
# Bắt buộc nếu muốn dùng Gemini Live STT & dịch tiếng Việt đối phương
GEMINI_API_KEY=<DAN_GEMINI_API_KEY_CUA_BAN>

# Khuyên dùng: khóa chặt Origin chỉ cho phép đúng Extension ID này kết nối WS
FLUENCIEER_EXTENSION_ID=<DAN_EXTENSION_ID_32_KY_TU>

# Tùy chọn: dùng "whisper" để nhận diện giọng đối phương 100% offline trên CPU (mặc định: gemini)
# FLUENCIEER_OPPONENT_STT=gemini
```

### Bước 5 — Khởi chạy Local Server (chọn 1 trong 2 cách)

#### Cách A — Chạy từ Terminal (phù hợp phát triển & xem log thời gian thực)
```powershell
cd local-server
.venv\Scripts\python.exe -m app.main
```
Terminal sẽ hiển thị khi sẵn sàng:
```text
[HH:MM:SS.mmm] [SIDECAR] llama-server ready | port=8081 startup_ms=1588.6 vram_mb=1077.00 ...
[Fluencieer] WS listening on ws://127.0.0.1:8765 | Pairing code: XXXXXX
```

#### Cách B — Chạy ứng dụng khay hệ thống (System Tray, không cửa sổ Terminal) hoặc đóng gói `.exe`
- **Chạy trực tiếp chế độ Tray:**
  ```powershell
  cd local-server
  .venv\Scripts\pythonw.exe -m app.tray
  ```
- **Đóng gói thành `Fluencieer.exe` & bộ cài Windows (tùy chọn):**
  ```powershell
  cd local-server
  .venv\Scripts\pip.exe install pyinstaller
  .venv\Scripts\pyinstaller.exe packaging\Fluencieer.spec --noconfirm
  ```
  Sau đó mở [`local-server/packaging/Fluencieer-Setup.iss`](local-server/packaging/Fluencieer-Setup.iss) bằng **Inno Setup 6** để tạo `Fluencieer-Setup.exe`. Khi người dùng gỡ cài đặt qua **Uninstall** trong Windows, bộ cài tự động chạy `Fluencieer.exe --cleanup-all` để tắt tiến trình nền, xóa khóa khởi động cùng Windows, xóa API key trong Windows Credential Manager và dọn sạch `%LOCALAPPDATA%\Fluencieer`.

### Bước 6 — Kết nối & sử dụng trên Google Meet

1. Mở một phòng **Google Meet** trên Chrome.
2. Bấm biểu tượng **Fluencieer** trên thanh công cụ Chrome để mở **Side Panel**.
3. Extension sẽ **tự động kết nối 0-click** (`auth.auto`) tới `ws://127.0.0.1:8765` (không cần nhập mã 6 ký tự).
4. Bấm **Cấp quyền Micro** (chỉ cần 1 lần), dán hoặc tải file ghi chú `.txt / .md` nếu muốn AI bám sát tài liệu cuộc họp → bấm **Vào chế độ Live**.
5. Trong lúc họp:
   - Giọng đối phương được thu trực tiếp qua **Windows WASAPI Loopback** (bật/tắt nhanh bằng nút `Nghe: Bật/Tắt`, dịch tiếng Việt bằng nút `Dịch VI: Bật/Tắt`).
   - Khi bạn ngập ngừng, 1–3 nhánh tiếng Anh hiện ra tức thì → chọn nhánh bằng cách **đọc theo (Voice-Lock)**, nhấn phím **`1 / 2 / 3`**, hoặc **click chuột**.
   - Chọn nhánh có nhãn **`Kết câu ✓`** để kết thúc trọn câu mà không sinh thêm nhánh thừa.
   - Bấm **`Lưu .txt`** để tải biên bản hội thoại, **`Reset`** để làm mới phiên, hoặc **`Làm mới`** nếu vừa mở tab Meet mới.

### Xử lý sự cố thường gặp
- **PowerShell báo lỗi không chạy được `Activate.ps1`:** Chạy kèm `(Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned) ; (& <đường_dẫn_Activate.ps1>)`.
- **Side Panel chưa nhận tab Meet sau khi reload Extension:** Bấm nút **Làm mới** ngay trên màn hình chuẩn bị (không cần F5 trang Meet).
- **Chạy `Fluencieer.exe` không thấy giao diện:** Ứng dụng chạy ẩn dưới **khay hệ thống (System Tray)** góc dưới phải màn hình (bấm mũi tên `^` cạnh đồng hồ Windows); xem log chi tiết tại `%LOCALAPPDATA%\Fluencieer\tray.log`.

---

## 1. Tính năng hiện tại (Phases 1–4)

- **Gợi ý 1–3 nhánh động siêu nhanh (`P50 = 113.96 ms`, first partial `40.41 ms` trên RTX 3050):**
  - Prefill nền song song 3 slot (`n_predict=0`, `llama_ctx_size = 6144` / `2,048` tokens/slot, Sliding Window `1150 / 1400` tự động đẩy các câu đã nói xong vào ngữ cảnh để không bao giờ tràn KV trong cuộc họp 60 phút).
  - **Parallel Fact-Locking** (`top1 >= 68%`, chống bịa tên/số/ngày), **Adaptive Relative Confidence Floor** (`DIVERGENT-LOWP`, bể `32` ứng viên đầu câu, nhiệt độ bảo thủ `0.15/0.22/0.28`) kết hợp **Grounded Free-Decode Fallback** (`+FALLBACK`) bảo đảm không bao giờ trả màn hình trắng khi xác suất thấp.
  - Cắt câu sạch **Clean-Cut** đa ngành (không cắt nhầm danh từ họp phổ biến như `update`, `support`, `check`; `0%` lọt CJK), **loại bỏ thẳng nhánh trùng `overlap > 65%`** (`overlap = 0.00`).
  - Tự động **chaining sinh ngay lượt nhánh kế tiếp** ngay khi bạn khóa nhánh bằng phím `1/2/3` (đồng bộ `turn_epoch` chống ghi đè) hoặc `Voice-Lock`, giữ nguyên script xuyên suốt mạch nói.
  - Tra **Keyword & Collocation Gloss tiếng Việt** cục bộ (`< 1 ms`, **143** thuật ngữ họp đa ngành, không IPA, tương phản WCAG AAA `#475569`, tự ẩn dòng gloss khi nhánh không có từ cần chú thích).
- **Chuyển giọng nói của bạn thành chữ live (`Gemini Live STT` — Dual-Socket):**
  - `Dual-Socket Make-Before-Break` tự xoay vòng kết nối lúc `8:45` (trước mốc 10 phút), batch âm thanh `100 ms` (`3,200 bytes`), prewarm kết nối WSS ngay khi vào phiên Live, tự nhận `custom_vocabulary` tới **1,000 thuật ngữ**, và tự kết nối lại bền bỉ (backoff trần 30s) khi rớt mạng.
  - Chống lặp khi Gemini tự sửa câu cũ (`SequenceMatcher >= 0.80`), **Anchor-Word Voice-Lock** (dung sai giọng Việt trên cửa sổ 5 từ đầu, biên `>= 15%`), **tự sửa ngay phần nghe nhầm thành đúng nhánh đã khóa** (vd: `"for you have"` -> `"for your help"`, chỉ hiện đúng 1 lần tô xanh), luật **2 từ lệch liên tiếp** mới báo `off.script`, và tự bỏ mờ hoàn nguyên (`on.script`).
  - Tự rơi về **Degraded Mode** (kèm nút `Thử lại`) khi thiếu `GEMINI_API_KEY`, gặp `429` hoặc mất mạng — LLM cục bộ, phụ đề Meet và phím `1/2/3` vẫn chạy bình thường.
- **Chrome MV3 Side Panel tối ưu cho Google Meet (`320–420px`, `<= 560px` chiều cao):**
  - Chỉ gắn `MutationObserver` có phạm vi vào nút Mic, nút CC, sóng âm ô video và vùng phụ đề Meet (0 `document.body` observer, `< 3–5%` CPU), hỗ trợ giao diện Meet tiếng Anh & tiếng Việt, lọc phụ đề của chính mình thông minh (không bao giờ chặn phụ đề đối phương đã có tên rõ ràng).
  - **Hybrid VAD** (ưu tiên tín hiệu nói gốc của Google Meet `self_caption` / `self_tile` `0ms` + RMS thích ứng dự phòng `120ms`), `AudioWorklet` resample về `16 kHz PCM16` (an toàn tai nghe Bluetooth), pre-roll `300ms`, tự kiểm tra `permissions.query` & xử lý `devicechange` / rút tai nghe, hiện script live ngay trong pha `speaking_active`, dừng giọng `1.5s` hiện nhánh và giữ nhánh đọc `12s`.
  - Chọn nhanh nhánh bằng phím `1 / 2 / 3` ngay trên tab Meet (không ảnh hưởng khung chat), `Alt+1/2/3`, click chuột, hoặc đọc thẳng theo nhánh.
- **Bảo mật & vòng đời an toàn (`FR-13`, `FR-15`, `§5.5`):**
  - `llama-server.exe` gắn **Win32 Job Object** (`KILL_ON_JOB_CLOSE`, 0 tiến trình zombie), khóa `--api-key` ngẫu nhiên 256-bit, watchdog `/health` tự phục hồi mỗi 2s.
  - WebSocket chỉ mở trên `127.0.0.1`, kiểm tra chặt `Origin`, mã ghép nối 6 ký tự Crockford Base32 (TTL 5 phút, dùng 1 lần, khóa sau 5 lần sai) -> token phiên 256-bit chỉ giữ trong RAM (`0` secret trong `chrome.storage.local`), `max_clients=1`.
  - Xóa sạch bộ đệm RAM (`0x00`) và 3 KV slot GPU trong `~36 ms` (`< 1 giây` SLA, chặn wipe trùng thừa khi ngắt kết nối).

---

## 2. Kiến trúc hệ thống (Hybrid Local–Cloud · Zero-Leak Boundary)

```mermaid
flowchart TB
    subgraph EXT["Chrome MV3 Extension (chrome-extension/)"]
        MEET["Google Meet Tab (content-meet.ts)"]
        SW["Stateless Service Worker (background.ts)"]
        AUD["AudioWorklet + VAD Gate (audio-pipeline.ts)"]
        UI["Side Panel Surgical DOM (renderer.ts)"]
        WSC["Loopback WS Client (ws-client.ts)"]
    end

    subgraph LOCAL["Windows Local Server (local-server/ · 127.0.0.1)"]
        WSS["WS Server + Auth (ws_server.py · auth.py)"]
        COORD["Coordinator + Live Logs (main.py · runtime_log.py)"]
        CTX["Pinned Prefix + Sliding Window (context_manager.py)"]
        GLOSS["EN-VI Collocation Trie (gloss_trie.py)"]
        ALIGN["Voice-Lock + Alignment (alignment.py)"]
        ENG["3-Slot BranchEngine (branch_engine.py · clean_cut.py)"]
        GPU["llama-server.exe · Qwen2.5 1.5B GPU"]
        CPU["EnViT5-CT2-INT8 CPU (Phase 5 · 0 VRAM)"]
    end

    subgraph CLOUD["External Egress Allowlist"]
        STT["Gemini Live STT WSS (User PCM16 Only)"]
        GH["GitHub REST API (Phase 5 · 1x Pre-Meeting)"]
    end

    MEET <-->|"MEET_STATE · CAPTION · KEY_RELAY"| SW
    SW <-->|"BRANCHES_VISIBLE · VAD_SPEECH"| UI
    AUD -->|"16kHz PCM16 + Pause Trigger"| WSC
    UI <-->|"stt.delta · branch.result · voice.lock"| WSC

    WSC <==>|"ws://127.0.0.1:8765 (6-char -> 256-bit)"| WSS
    WSS <--> COORD
    COORD <--> CTX
    COORD <--> GLOSS
    COORD <--> ALIGN
    COORD <--> ENG
    ENG <-->|"HTTP Keep-Alive + SSE"| GPU
    COORD <-->|"User Audio Only"| STT
    COORD -.->|"Opponent EN -> VI"| CPU
    COORD -.->|"Pre-Meeting Issue/PR"| GH
```

> **Cam kết ranh giới dữ liệu (`0 byte` rò rỉ):** Tài liệu `.txt/.md`, ghi chú cuộc họp, phụ đề đối phương, ngữ cảnh LLM và bộ sinh nhánh **không bao giờ rời `127.0.0.1`**. Kênh ra ngoài duy nhất trong lúc họp là luồng PCM16 giọng nói của chính bạn (khi Mic Meet đang bật) tới Gemini Live STT.

---

## 3. Thông số đo thực tế trên RTX 3050 (4 GB VRAM, `llama_ctx_size = 6144`)

| Chỉ số | Kết quả đo thực tế | Mục tiêu |
|---|---:|---:|
| Khởi động `llama-server.exe` (`startup_ms`) | **1,588.6 ms (~1.59s)** | `<= 5,000 ms` |
| GPU VRAM riêng sidecar (`Qwen2.5 1.5B Q4_K_M`, `q8_0` KV) | **~1,077 MB (~1.05 GB)** | `<= 1,800 MB` |
| Windows Host RAM (Private / RSS) | **1,667 MB / 1,434 MB** | `<= 2,400 MB` |
| Độ trễ sinh nhánh warm 3-slot (`P50` / `P95`) | **113.96 ms / 117.56 ms** | `<= 180 ms / 250 ms` |
| Live E2E Voice-Cut Demo (`L03_20s.wav @ 6.5s`) | **First partial `40.41 ms` · Total `228.16 ms` · `overlap=0.00`** | `<= 250 ms` P95 |
| Xóa 3 slot KV (`wipe_ms` / disconnect teardown) | **35.6 – 37.5 ms / 0.16 ms** | `< 1,000 ms` |
| Bộ 5 cấp độ chất lượng nhánh (`test_10`) | **20/20 Recall · 20/20 Anti-Trap · 0/20 CJK** | `100%` sạch |
| Tra cứu Keyword Gloss (`GlossTrie`, 143 từ) | **`< 1 ms`** | `< 5 ms` |

---

## 4. Cấu trúc thư mục

```text
.
├── local-server/                 # Python 3.11+ asyncio Local Server
│   ├── app/
│   │   ├── main.py               # Điều phối WS, STT, Alignment, BranchEngine & CLI
│   │   ├── config.py             # Giải quyết đường dẫn asset & tự đọc local-server/.env
│   │   ├── auth.py               # Crockford Base32 6 ký tự, token 256-bit, Origin check
│   │   ├── sidecar.py            # Win32 Job Object, llama-server.exe, watchdog /health
│   │   ├── ws_server.py          # Loopback WS server (127.0.0.1, 1s auth, max_clients=1)
│   │   ├── branch_engine.py      # 3-slot parallel prefill, Fact-Locking, SSE early-stop
│   │   ├── clean_cut.py          # 5 lớp lọc câu lửng, ngoặc lẻ, CJK, dedup
│   │   ├── context_manager.py    # Pinned Prefix (<=512) + Sliding Window + zero-fill wipe
│   │   ├── vocab_extractor.py    # Trích xuất từ vựng TF-IDF & tóm tắt cục bộ (<200ms)
│   │   ├── gloss_trie.py         # Trie collocation EN->VI (<1ms, không IPA)
│   │   ├── gemini_stt.py         # Dual-Socket Make-Before-Break Gemini Live STT proxy
│   │   ├── alignment.py          # Anchor-Word Voice-Lock, Alignment & 2-word Off-Script
│   │   ├── downloader.py         # Tải model HTTP Range resumable + SHA-256 + chống Zip-Slip
│   │   ├── diagnostics.py        # Ring buffer chỉ lưu số liệu (không lưu text/audio)
│   │   └── runtime_log.py        # Log thời gian thực có timestamp & độ trễ ms
│   ├── assets/                   # model_manifest.json, en_vi_gloss_core.json (143 mục đa ngành)
│   ├── scripts/                  # demo_voice_cut.py (Demo E2E cắt file WAV + Context + STT + LLM)
│   ├── tests/                    # Bộ unit & integration tests (pytest)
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
│       └── sidepanel/            # WS client, AudioPipeline/VAD, StateStore, Renderer, CSS
└── sandbox-test/                 # Bộ benchmark phần cứng (test_1..test_10) & model dev
```

---

## 5. Kiểm thử, Benchmark & Demo E2E trên máy

```powershell
# Chạy toàn bộ unit & WS integration tests (Phases 1-4)
local-server\.venv\Scripts\pytest.exe local-server/tests -q

# Kiểm tra đường dẫn model/binary tự động phát hiện
cd local-server
.venv\Scripts\python.exe -m app.main --print-config
.venv\Scripts\python.exe -m app.main --check-assets

# Benchmark độ trễ sinh nhánh 3-slot warm trực tiếp trên GPU RTX 3050
.venv\Scripts\python.exe -m app.main --benchmark-branch

# Kiểm tra kết nối WS bằng mã ghép nối 6 ký tự (mở terminal thứ 2 khi server đang chạy)
.venv\Scripts\python.exe -m app.main --probe-code <MA_6_KY_TU>
```

### Chạy Demo E2E cắt file voice thực tế (`demo_voice_cut.py`)
Stream trực tiếp file `.wav` trong `sandbox-test/audio_samples/long/` (tự động xử lý cả `16 kHz mono` và `48 kHz stereo`) qua toàn bộ pipeline thật (`Context` + `Gemini Live STT` + `RTX 3050 Qwen2.5 1.5B`) và cắt tại một thời điểm bất kỳ:

```powershell
# Chọn ngẫu nhiên file voice & điểm cắt + phát loa Windows trong lúc demo
local-server\.venv\Scripts\python.exe local-server\scripts\demo_voice_cut.py --play

# Chỉ định file, thời điểm cắt (giây) và ngữ cảnh cuộc họp riêng
local-server\.venv\Scripts\python.exe local-server\scripts\demo_voice_cut.py --file L03_20s.wav --cut 6.5 --play --notes-text "Q3 budget review with Finance. Target 15% savings before October 15." --opponent "Can you walk us through the current status and next steps?"
```

---

## 6. Lộ trình phát triển (Roadmap)

| Phase | Milestone | Nội dung chính | Trạng thái |
|---|---|---|---|
| **Phase 1** | M1 | Local Server Core, Win32 Job Object sidecar, Loopback WS Auth, Resumable SHA-256 Downloader | Hoàn thành |
| **Phase 2** | M1 | 3-Slot Branch Engine (`P50 = 114ms`, `DIVERGENT-LOWP`, `+FALLBACK`), Sliding Window tự tách câu, Gloss Trie 143 từ | Hoàn thành |
| **Phase 3** | M1 | Chrome MV3 Extension (Vanilla TS + esbuild), ARIA Meet Observer, AudioWorklet + Hybrid Meet VAD | Hoàn thành |
| **Phase 4** | M2 | Gemini Live Dual-Socket STT (`100ms` batch, prewarm), Anchor-Word Voice-Lock sửa phần nghe nhầm, Instant Chaining, Demo E2E Voice-Cut | Hoàn thành |
| **Phase 5** | M2 | Dịch phụ đề đối phương trên CPU (`EnViT5-CT2-INT8`, `0 VRAM`) & GitHub Issue/PR Fetcher trước họp | Kế tiếp |
| **Phase 6** | M2 | System Tray (`pystray`), OS Keychain (`keyring`), BYOK UI, đóng gói `.exe` & Soak Test 60 phút | Kế hoạch |

---

## 7. Bản quyền

Dự án được phát triển và phân phối nội bộ bởi nhóm **Fluencieer**.
