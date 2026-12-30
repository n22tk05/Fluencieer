# Fluencieer Local Server (`local-server/`)

Máy chủ xử lý cục bộ viết bằng **Python 3.11+ AsyncIO**, đảm nhiệm toàn bộ luồng thời gian thực trên `127.0.0.1`: nhận âm thanh 16 kHz từ Chrome Extension, thu loa đối phương qua Windows WASAPI Loopback, phân loại lượt nói DSP, truy xuất **1-Hop Knowledge GraphRAG**, sinh song song **3 nhánh câu nói** trên `llama-server` (`Qwen2.5-3B-Instruct Q4_K_M`), ghi nhật ký JSONL và phục vụ **White-Box Web Inspector**.

---

## 1. Cổng dịch vụ & Giao thức (100% Loopback `127.0.0.1`)

| Cổng mặc định | Dịch vụ | Vai trò |
|---|---|---|
| `ws://127.0.0.1:8765` | Extension WebSocket Hub (`app/core/ws_server.py`) | Kênh duy nhất giao tiếp với Chrome Extension (kiểm tra chặt `Origin`, token 256-bit, `max_clients=1`). Hỗ trợ binary frames (`0x01` micro người dùng, `0x02` âm thanh tab Meet dự phòng) và JSON control events. |
| `http://127.0.0.1:8081` | `llama-server.exe` Sidecar (`app/llm/sidecar.py`) | Tiến trình CUDA nội bộ gắn **Win32 Job Object** (`KILL_ON_JOB_CLOSE`), chạy `Qwen2.5-3B-Instruct Q4_K_M` với `-c 6144 -np 3 --kv-unified --no-cache-idle-slots` và khóa `--api-key` ngẫu nhiên mỗi phiên. |
| `http/ws://127.0.0.1:8766` | White-Box Inspector Server (`app/core/inspector_server.py`) | Phát luồng sự kiện 9 tầng thời gian thực qua WebSocket và phục vụ API đọc/phát lại các tệp `session_logs/*.jsonl`. |

---

## 2. Kiến trúc phân tầng theo Domain (`app/`)

```text
local-server/
├── app/
│   ├── main.py                      # Điều phối trung tâm (Orchestrator): phiên live, chaining, prefill, teardown FR-15
│   ├── cli.py                       # Các lệnh phụ trợ (--print-config, --check-assets, --download-assets)
│   ├── tray.py                      # Giao diện khay hệ thống Windows (pystray)
│   ├── core/                        # Hạ tầng mạng, bảo mật, cấu hình & quan sát
│   │   ├── config.py                # Đọc local-server/.env, giải quyết đường dẫn model & cổng
│   │   ├── auth.py                  # Crockford Base32, token phiên 256-bit, kiểm tra Origin Extension
│   │   ├── ws_server.py             # Loopback WS server (1s auth timeout, max_clients=1)
│   │   ├── event_bus.py             # EventBus 9 tầng phát telemetry + lưu JSONL mặc định
│   │   ├── inspector_server.py      # HTTP/WS server (:8766) cho Web Inspector (live & replay)
│   │   ├── session_recorder.py      # Ghi transcript đọc nhanh (session_logs/session-*.txt)
│   │   ├── runtime_log.py           # Log console có timestamp & độ trễ ms
│   │   └── diagnostics.py           # Ring buffer chỉ lưu số liệu hệ thống (không lưu text/audio)
│   ├── stt/                         # Thu âm 2 chiều, STT, DSP TurnClassifier, Voice-Lock & StageRouter
│   │   ├── user_stt.py              # Router User STT: Gemini Live | Deepgram Nova-3 | faster-whisper CPU
│   │   ├── gemini_stt.py            # Dual-Socket Make-Before-Break Gemini Live STT proxy + resolve BYOK key
│   │   ├── opponent_stt.py          # STT giọng đối phương (Gemini Live / faster-whisper)
│   │   ├── wasapi_loopback.py       # Thu loa Google Meet trực tiếp qua Windows WASAPI Loopback
│   │   ├── turn_classifier.py       # DSP 100Hz HPF + noise floor + luật đuôi câu (SPEAKING / THINKING_PAUSE / TURN_END)
│   │   ├── alignment.py             # Phonetic Voice-Lock (ngưỡng 0.78, margin 0.15) & đếm consumed_words đơn điệu
│   │   └── stage_router.py          # Bộ định tuyến 4 giai đoạn CPU <1ms (present | qa | negotiate | close)
│   ├── knowledge/                   # Đồ thị Tri thức, Fact Sub-Graph & Truy xuất 1-Hop
│   │   ├── knowledge_graph.py       # Trích xuất 6 loại nút, 7 loại cạnh, FactItem Sub-Graph & grounded hotwords
│   │   ├── graph_retriever.py       # Truy xuất 1-hop (0.70 ONNX + 0.30 BM25 + lần cạnh Fact Links + Pure Silence Gate)
│   │   ├── doc_retriever.py         # Hybrid retriever dự phòng theo đoạn tài liệu
│   │   ├── semantic_embedder.py     # Singleton CPU ONNX embedder (BAAI/bge-small-en-v1.5)
│   │   ├── github_context.py        # Tải README + 10 commits + Issues từ GitHub REST API
│   │   └── vocab_extractor.py       # Trích xuất thuật ngữ ưu tiên cục bộ
│   ├── memory/                      # Bộ nhớ 5 tầng KV-Cache & Tóm tắt trượt
│   │   ├── context_manager.py       # Quản lý Tier 0–4 giữ shared_head bất biến byte-level + zero-fill FR-15
│   │   └── running_digest.py        # Nén lượt cũ chạy nền + rút Live Graph Delta (override / gap / final)
│   └── llm/                         # Suy luận GPU 3-Slot, Hậu xử lý & Dịch bất đồng bộ
│       ├── sidecar.py               # Khởi chạy/giám sát llama-server.exe, watchdog /health, Win32 Job Object
│       ├── branch_engine.py         # Giải mã song song 3 slot GPU, chống lặp (0.65), theo dõi timings.cache_n
│       ├── clean_cut.py             # Cắt câu hoàn chỉnh (8–18 từ), chặn CJK, nhãn slide & câu chào chatbot
│       ├── gloss_trie.py            # Từ điển Trie EN→VI cục bộ (<1ms, core + overlay theo phiên)
│       ├── translator_gemini.py     # Dịch đối phương & dịch gộp 1–3 nhánh VI bất đồng bộ (Gemini Flash-Lite)
│       └── downloader.py            # Tải asset HTTP Range resumable + kiểm tra SHA-256 + chống Zip-Slip
├── assets/
│   ├── model_manifest.json          # Danh sách & mã băm SHA-256 của llama-server, DLL CUDA và GGUF
│   └── en_vi_gloss_core.json        # Bộ từ điển collocation EN→VI lõi cho GlossTrie
├── scripts/                         # Công cụ demo & kiểm chứng thực tế
│   ├── demo_10_turns_readme.py      # Mô phỏng hội thoại 10 lượt trên tài liệu mẫu
│   ├── demo_voice_cut.py            # Kiểm thử cắt câu & giọng nói
│   ├── eval_translation_context.py  # Đánh giá chất lượng dịch có ngữ cảnh
│   ├── soak_monitor.py              # Giám sát VRAM/RAM cho bài soak test 60 phút
│   └── test_opponent_voice_samples.py
└── tests/                           # Bộ kiểm thử thuần Python (run_all.py + 11 file test)
```

---

## 3. Cài đặt & Cấu hình môi trường

```powershell
cd local-server
python -m venv .venv
.venv\Scripts\pip.exe install -e ".[dev]"
```

Copy [`.env.example`](./.env.example) thành `local-server/.env`:

| Biến môi trường | Mặc định | Mô tả |
|---|---|---|
| `FLUENCIEER_EXTENSION_ID` | *(bắt buộc)* | ID 32 ký tự của Chrome Extension để khóa chặt `Origin` WebSocket. |
| `FLUENCIEER_WS_PORT` | `8765` | Cổng WebSocket phục vụ Chrome Extension. |
| `FLUENCIEER_LLAMA_PORT` | `8081` | Cổng nội bộ của `llama-server.exe`. |
| `FLUENCIEER_USER_STT` | `gemini` | Backend STT người dùng: `gemini` \| `deepgram` \| `whisper`. |
| `FLUENCIEER_OPPONENT_STT` | `gemini` | Backend STT đối phương: `gemini` \| `whisper`. |
| `GEMINI_API_KEY` | *(từ keyring hoặc `.env`)* | Dùng cho Gemini Live STT, trích xuất Knowledge Graph và dịch VI. Ưu tiên đọc từ Windows Credential Manager (`keyring`) nếu đã lưu qua Side Panel. |
| `DEEPGRAM_API_KEY` | — | Bắt buộc khi `FLUENCIEER_USER_STT=deepgram`. |
| `FLUENCIEER_DEEPGRAM_MODEL` | `nova-3` | Tên model Deepgram Streaming. |
| `FLUENCIEER_GEMINI_STT_MODEL` | `gemini-3.5-transcribe-live` | Model Gemini Live STT. |
| `GITHUB_TOKEN` | *(tùy chọn)* | Token GitHub khi tải ngữ cảnh từ repository private. |
| `FLUENCIEER_MODEL_DIR` | `%LOCALAPPDATA%\Fluencieer` | Thư mục lưu model GGUF (~2.0 GB) và `llama-server` (nên trỏ sang ổ đĩa khác nếu ổ C: đầy). |
| `FLUENCIEER_LLAMA_CACHE_RAM` | *(mặc định)* | Đặt `0` nếu muốn đo mức tiêu thụ RAM host thấp nhất. |

---

## 4. Các lệnh chạy thường dùng

```powershell
cd local-server

# Khởi chạy Local Server (tự tải & xác thực SHA-256 asset ở lần đầu)
.venv\Scripts\python.exe -m app.main

# Khởi chạy kèm System Tray
.venv\Scripts\python.exe -m app.tray

# Tải trước toàn bộ asset mà chưa khởi chạy server
.venv\Scripts\python.exe -m app.main --download-assets

# Kiểm tra cấu hình hiện tại & trạng thái asset
.venv\Scripts\python.exe -m app.main --print-config
.venv\Scripts\python.exe -m app.main --check-assets
```

---

## 5. Kiểm thử (`tests/`)

Toàn bộ test viết bằng Python thuần (in chi tiết kết quả trực tiếp ra terminal):

```powershell
cd local-server

# Chạy toàn bộ 11 bộ test
.venv\Scripts\python.exe tests/run_all.py

# Hoặc chạy riêng từng module
.venv\Scripts\python.exe tests/test_turn_classifier.py
.venv\Scripts\python.exe tests/test_knowledge_graph.py
.venv\Scripts\python.exe tests/test_graph_retriever_and_pipeline_e2e.py
.venv\Scripts\python.exe tests/test_running_digest_and_two_tier_memory.py
.venv\Scripts\python.exe tests/test_branch_engine.py
.venv\Scripts\python.exe tests/test_whitebox_inspector.py
.venv\Scripts\python.exe tests/test_semantic_retrieval.py
.venv\Scripts\python.exe tests/test_user_stt.py
.venv\Scripts\python.exe tests/test_github_context.py
.venv\Scripts\python.exe tests/test_context_and_vocab.py
.venv\Scripts\python.exe tests/test_gloss_and_clean_cut.py
```

### Nhật ký phiên (`session_logs/`)
Mỗi phiên họp tự động lưu 2 tệp trong `local-server/session_logs/`:
- `session-YYYYMMDD-HHMMSS.txt`: bản ghi ngắn gọn (lời bạn nói, nhánh gợi ý, `voice.lock`, độ trễ ms) để đọc nhanh.
- `session-YYYYMMDD-HHMMSS.jsonl`: luồng sự kiện trắng 9 tầng đầy đủ để nạp vào chế độ **Phát lại (Replay)** trên [White-Box Web Inspector](../web/README.md).
