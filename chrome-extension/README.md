# Fluencieer Chrome MV3 Extension (`chrome-extension/`)

Tiện ích **Chrome Manifest V3 Side Panel** gắn trực tiếp bên cạnh **Google Meet**, xây dựng bằng **Vanilla TypeScript + `esbuild`** (không phụ thuộc framework nặng để giữ độ trễ DOM dưới 1ms và tránh giật khung hình trong cuộc họp video).

---

## 1. Tính năng giao diện & trải nghiệm thời gian thực

- **Zero-Jump Reading Progress (`renderer.ts`, `sidepanel.css`):**
  - Khung transcript `.script-box` cố định chiều cao 2 dòng (`2.84em`) nên các bản cập nhật interim STT không bao giờ làm rung hoặc đẩy 3 thẻ gợi ý bên dưới.
  - Khi **Phonetic Voice-Lock** nhận diện bạn bắt đầu đọc theo nhánh `#k`, nhánh `#k` đứng yên tại chỗ, 2 nhánh còn lại mờ đi (`0.34`), các từ bạn đã đọc mờ dần đơn điệu (`consumed_words`) để mắt luôn bám đúng từ tiếp theo.
- **Look-Ahead Chaining (0ms Promote):**
  - Trong lúc bạn đang đọc nhánh đã khóa, Local Server âm thầm sinh sẵn 3 nhánh nối tiếp (`chained=True`) và hiển thị gọn ở khung **"Tiếp theo sau khi đọc xong"**. Khi bạn đọc hết câu và dừng (hoặc click chọn), bộ nhánh kế tiếp được đẩy lên làm nhánh chính trong `0ms`.
- **Phụ đề tiếng Việt bất đồng bộ & Gloss thuật ngữ:**
  - Các nhánh tiếng Anh hiển thị ngay lập tức; bản dịch tiếng Việt từ Gemini Flash-Lite (`branch.translations`) gắn vào bên dưới ngay khi về tới mà không làm chậm nhánh gốc.
  - Rê chuột vào thẻ nguồn RAG để xem trích đoạn tài liệu gốc (`source_snippet`).
- **Màn hình chuẩn bị (Prep Controls):**
  - Nạp ngữ cảnh bằng link **GitHub Repo / Issue / Commit / PR**, dán ghi chú văn bản, hoặc tải file `.txt` / `.md`.
  - Quản lý **BYOK `GEMINI_API_KEY`** (lưu/xóa an toàn qua loopback tới Windows Credential Manager của Local Server — `0` secret trong `chrome.storage.local`).
  - Điều khiển phím tắt **`1 / 2 / 3`** (hoạt động cả khi đang focus trong tab Google Meet nhờ relay từ `content-meet.ts`).

---

## 2. Cấu trúc mã nguồn

```text
chrome-extension/
├── manifest.json                 # Khai báo Chrome MV3 (sidePanel, activeTab, scripting, storage)
├── esbuild.config.mjs            # Cấu hình đóng gói siêu tốc ra thư mục dist/
├── package.json                  # Scripts: build, watch, typecheck
├── tsconfig.json
├── public/
│   ├── sidepanel.html            # Khung HTML của Side Panel
│   └── permissions.html          # Trang xin quyền Micro 1 lần (tránh bị Chrome chặn trong Side Panel)
└── src/
    ├── shared/
    │   └── protocol.ts           # Hợp đồng kiểu dữ liệu IPC (Extension) & WebSocket (:8765)
    ├── background/
    │   └── background.ts         # Service Worker stateless điều phối tab Meet & mở Side Panel
    ├── content/
    │   └── content-meet.ts       # Quan sát trạng thái tab Google Meet + chuyển tiếp phím tắt 1/2/3
    ├── worklet/
    │   └── pcm-worklet.ts        # AudioWorklet thu micro & resample xuống 16 kHz PCM16 (khung 20ms)
    ├── permissions/
    │   └── permissions.ts        # Logic trang cấp quyền Micro 1 lần
    └── sidepanel/
        ├── main.ts               # Điểm vào Side Panel, khởi tạo WS, audio & gắn sự kiện UI
        ├── audio-pipeline.ts     # Quản lý MediaStream (echoCancellation + AGC, tắt noiseSuppression gắt) & gửi PCM16
        ├── ws-client.ts          # Client WebSocket kết nối 127.0.0.1:8765, tự nối lại & gửi binary channel 0x01
        ├── state-store.ts        # Trạng thái phiên cục bộ (RAM only)
        ├── renderer.ts           # Surgical DOM Renderer (Zero-Jump, Voice-Lock fade, Look-Ahead & VI subtitles)
        ├── prep-controls.ts      # Màn hình chuẩn bị (GitHub fetcher, file/notes, BYOK API key UI)
        ├── history.ts            # Lịch sử hội thoại & lời đối phương kèm bản dịch VI
        ├── script-utils.ts       # Xử lý hiển thị khung script 2 dòng & chuẩn hóa chữ đã đọc
        └── sidepanel.css         # Giao diện Minimal Dark cho Side Panel
```

---

## 3. Cài đặt, Build & Phát triển

```powershell
cd chrome-extension
npm install

# Build sản phẩm ra thư mục dist/
npm run build

# Chế độ tự động build lại khi sửa code
npm run watch

# Kiểm tra kiểu TypeScript (không xuất file build)
npm run typecheck
```

### Nạp vào Google Chrome
1. Truy cập `chrome://extensions` và bật **Developer mode**.
2. Bấm **Load unpacked** → chọn thư mục **`chrome-extension\dist`**.
3. Copy **Extension ID (32 ký tự)** dán vào `FLUENCIEER_EXTENSION_ID` trong `local-server/.env`.
4. Sau mỗi lần chạy `npm run build`, bấm nút **Reload** trên thẻ tiện ích tại `chrome://extensions` (nếu Side Panel chưa bắt lại tab Meet, chỉ cần bấm nút **Làm mới** trên màn hình chuẩn bị).

---

## 4. Nguyên tắc âm thanh & bảo mật

- **Âm thanh micro:** Giữ `echoCancellation: true` và `autoGainControl: true`, nhưng **tắt `noiseSuppression` gắt** của trình duyệt để không cắt mất phụ âm cuối (`/t/`, `/d/`, `/s/`, `/k/`) vốn rất quan trọng cho STT tiếng Anh của người Việt.
- **Không lưu bí mật trên trình duyệt:** Token phiên chỉ tồn tại trong RAM; API key BYOK chỉ đi qua `ws://127.0.0.1:8765` để Local Server cất vào OS Keychain.
