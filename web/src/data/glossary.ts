export interface GlossaryEntry {
  title: string;
  description: string;
}

export const GLOSSARY: Record<string, GlossaryEntry> = {
  KV: {
    title: 'KV-Cache (Key-Value Cache)',
    description:
      'Bộ nhớ đệm trạng thái Attention của mô hình Qwen trên GPU. Khi phần đầu prompt (Shared Head) trùng khớp lượt trước, llama-server tái sử dụng cache_n token mà không cần tính lại, giúp giảm mạnh độ trễ TTFT.',
  },
  'Shared Head': {
    title: 'Shared Head (Phần đầu Prompt dùng chung)',
    description:
      'Đoạn prompt cố định chứa System Prompt, Pinned Context, Running Digest, Recent Turns và 1-hop Subgraph dùng chung cho cả 3 GPU Slot. Được mã hóa bằng hash để kiểm tra KV-Cache có tái sử dụng được hay không.',
  },
  TTFT: {
    title: 'TTFT (Time To First Token)',
    description:
      'Thời gian tính bằng mili-giây từ lúc gửi yêu cầu tới llama-server đến khi sinh ra token đầu tiên. TTFT thấp đồng nghĩa gợi ý xuất hiện gần như tức thì khi bạn ngập ngừng.',
  },
  WPM: {
    title: 'WPM (Words Per Minute)',
    description:
      'Tốc độ nói trung bình của bạn tính theo số từ tiếng Anh mỗi phút, đo trên cửa sổ gần nhất để đánh giá độ trôi chảy.',
  },
  RMS: {
    title: 'RMS (Root Mean Square)',
    description:
      'Biên độ năng lượng hiệu dụng của tín hiệu âm thanh theo từng khung thời gian. Dùng để phân biệt tiếng nói thật với nhiễu nền và phát hiện đối phương đang nói qua loa.',
  },
  'Noise Floor': {
    title: 'Noise Floor (Ngưỡng nhiễu nền)',
    description:
      'Mức RMS nền của micro khi bạn không nói, được hệ thống cập nhật thích nghi liên tục để tính tỷ số tín hiệu trên nhiễu (SNR).',
  },
  SNR: {
    title: 'SNR (Signal-to-Noise Ratio)',
    description:
      'Tỷ lệ giữa cường độ tiếng nói (Mic RMS) và ngưỡng nhiễu nền (Noise Floor). SNR cao giúp TurnClassifier nhận diện chính xác điểm bắt đầu và kết thúc lời nói.',
  },
  HPF: {
    title: 'HPF 100Hz (High-Pass Filter)',
    description:
      'Bộ lọc thông cao cắt tần số dưới 100Hz trước khi đo RMS nhằm loại bỏ tiếng ù quạt, điều hòa hoặc rung bàn micro.',
  },
  STT: {
    title: 'STT (Speech-to-Text)',
    description:
      'Hệ thống nhận dạng giọng nói chuyển âm thanh thành văn bản theo thời gian thực. Fluencieer tách riêng 2 luồng: micro của bạn (Deepgram Nova-3 / Whisper) và loa đối phương (Gemini Live / faster-whisper).',
  },
  WASAPI: {
    title: 'WASAPI Loopback',
    description:
      'Cơ chế thu trực tiếp âm thanh phát ra loa Windows (giọng đối phương trong cuộc họp) không cần cáp ảo. Khi loa im lặng hoàn toàn, Fluencieer bơm khung im lặng (Silence Injection) để giữ kết nối ổn định.',
  },
  Ducking: {
    title: 'Ducking (Đè loa đối phương khi bạn nói)',
    description:
      'Khi micro của bạn phát hiện tiếng nói, hệ thống tạm đè (mute) luồng thu loa đối phương (WASAPI Loopback) trong cửa sổ duck_window_s (mặc định 1.25s) để tránh giọng bạn hoặc âm thanh dội bị nhận nhầm thành lời đối phương.',
  },
  Prefix: {
    title: 'Spoken Prefix (Tiền tố câu đang nói)',
    description:
      'Đoạn câu nói hiện tại (và các nhánh bạn vừa voice.lock trong cùng lượt nối tiếp) được truyền trực tiếp vào prompt & truy vấn RAG để AI sinh câu tiếp theo nối mượt vào đúng chỗ bạn đang dừng.',
  },
  'Voice Lock': {
    title: 'Voice Lock (Chốt nhánh bằng giọng nói)',
    description:
      'Khi bạn bắt đầu đọc theo một trong 3 nhánh gợi ý, hệ thống tự động khóa (lock) nhánh đó và lập tức nối nó vào prefix để sinh bộ nhánh kế tiếp (chaining) mà không cần bấm tay.',
  },
  Backchannel: {
    title: 'Backchannel (Tiếng đệm phản hồi ngắn)',
    description:
      'Các câu đáp rất ngắn của đối phương như "yeah", "uh-huh", "right", "okay" khi bạn vẫn đang trình bày. Hybrid Gate bỏ qua backchannel để không cướp lượt sinh gợi ý.',
  },
  'Hybrid Gate': {
    title: 'Hybrid Gate (Cổng quyết định lượt)',
    description:
      'Bộ lọc kết hợp tín hiệu âm thanh DSP và ngữ cảnh ngôn ngữ để quyết định chấp nhận (ACCEPTED), hoãn lại (DEFERRED), bỏ trùng tiền tố (DEDUP) hay bỏ qua backchannel.',
  },
  '1-hop': {
    title: '1-hop Subgraph (Đồ thị lân cận bậc 1)',
    description:
      'Từ nút hạt giống (Seed Node) khớp nhất với câu hiện tại, GraphRetriever chỉ lấy thêm các nút nối trực tiếp 1 cạnh đạt điểm liên quan ≥ 0.32 để giữ prompt gọn trong trần 2048 token.',
  },
  Seed: {
    title: 'Seed Node (Nút hạt giống chủ đề)',
    description:
      'Nút trung tâm trong Knowledge Graph được chọn làm trọng tâm cho lượt nói hiện tại dựa trên độ tương đồng Cosine + BM25 và quán tính chủ đề (Topic Inertia).',
  },
  BM25: {
    title: 'BM25 (Best Matching 25)',
    description:
      'Thuật toán tìm kiếm khớp từ khóa chính xác có trọng số TF-IDF. Kết hợp cùng vector Cosine để bắt chuẩn các thuật ngữ kỹ thuật hoặc tên riêng trong tài liệu.',
  },
  Cosine: {
    title: 'Cosine Similarity (Độ tương đồng ngữ nghĩa)',
    description:
      'Điểm đo góc giữa hai vector nhúng (embedding ONNX BGE-small) của câu đang nói và nội dung nút đồ thị, giúp tìm đúng chủ đề ngay cả khi bạn dùng từ đồng nghĩa.',
  },
  'Relevance Floor': {
    title: 'Relevance Floor (Ngưỡng sàn 0.32)',
    description:
      'Các nút hàng xóm 1-hop có điểm liên quan nhỏ hơn 0.32 sẽ bị loại khỏi Subgraph (hiển thị viền đứt nét màu hổ phách) để tránh bơm thông tin nhiễu vào mô hình.',
  },
  Sanitized: {
    title: 'Sanitized Graph (Đồ thị đã làm sạch)',
    description:
      'Kết quả sau khi Fluencieer kiểm duyệt JSON thô từ Gemini: cắt quá giới hạn 24 nút / 64 cạnh, xóa cạnh treo, chuẩn hóa ID, loại từ khóa ảo giác không có trong tài liệu gốc và bổ sung thuật ngữ từ Regex.',
  },
  VRAM: {
    title: 'VRAM (Video RAM GPU)',
    description:
      'Dung lượng bộ nhớ card đồ họa đang tiêu thụ bởi llama-server. Fluencieer đặt trần an toàn 2800 MB để chạy mượt trên GPU 4GB cùng các ứng dụng họp video.',
  },
  RSS: {
    title: 'RSS (Resident Set Size)',
    description:
      'Lượng RAM vật lý thực tế mà tiến trình local-server đang chiếm giữ trên máy tính.',
  },
  Digest: {
    title: 'Running Digest (Bản tóm tắt trượt)',
    description:
      'Bản tóm tắt ngắn gọn các lượt hội thoại cũ đã bị đẩy khỏi cửa sổ Recent Turns. Giúp LLM nhớ mạch toàn buổi họp mà không vượt ngân sách 2048 token.',
  },
  Eviction: {
    title: 'Eviction (Đẩy lượt cũ khỏi bộ nhớ gần)',
    description:
      'Khi cửa sổ Recent Turns vượt ngân sách token, các lượt cũ nhất sẽ được đẩy ra và nén vào Running Digest để nhường chỗ cho câu nói mới.',
  },
  Waterfall: {
    title: 'Latency Waterfall (Thác độ trễ từng chặng)',
    description:
      'Biểu đồ thanh ngang tách rõ tổng độ trễ đầu-cuối (E2E) thành từng giai đoạn: chờ im lặng → truy xuất Graph → Prefill → Decode GPU → tra từ điển GlossTrie.',
  },
  'AI Miss': {
    title: 'AI Miss (Gợi ý lệch ý người dùng)',
    description:
      'Xảy ra tại thời điểm TURN_END khi câu bạn thực sự nói ra có độ tương đồng thấp với cả 3 nhánh AI gợi ý — là điểm ưu tiên cần xem lại để tinh chỉnh tài liệu hoặc prompt.',
  },
  'Anti-Repeat': {
    title: 'Anti-Repeat (Bộ lọc chống lặp ý)',
    description:
      'So sánh nhánh LLM mới sinh với câu bạn vừa nói hoặc các nhánh khác; nếu tỷ lệ trùng từ vượt ngưỡng 0.65 thì nhánh bị đánh dấu loại để tránh gợi ý sáo rỗng.',
  },
  'Clean-Cut': {
    title: 'Clean-Cut (Cắt câu gọn gàng)',
    description:
      'Hậu xử lý cắt nhánh gợi ý tại ranh giới mệnh đề tự nhiên thay vì cắt cụt giữa từ khi chạm giới hạn n_predict; nếu câu quá dài có thể lùi về câu đầu tiên (S1).',
  },
  GlossTrie: {
    title: 'GlossTrie (Từ điển chú giải nhanh)',
    description:
      'Cấu trúc cây tiền tố (Trie) quét văn bản tiếng Anh dưới 1ms để gắn nghĩa tiếng Việt cho thuật ngữ chuyên ngành ngay trên nhánh gợi ý.',
  },
  Overlay: {
    title: 'Overlay Dictionary (Lớp từ điển phủ theo phiên)',
    description:
      'Các thuật ngữ chuyên biệt rút ra từ tài liệu chuẩn bị của riêng buổi họp hiện tại, phủ lên trên bộ từ điển lõi (Core) của GlossTrie.',
  },
  Prefill: {
    title: 'Prefill (Nạp trước ngữ cảnh lên GPU)',
    description:
      'Bước chạy trước Shared Head vào llama-server ngay khi có ngữ cảnh mới để làm ấm KV-Cache, giúp 3 GPU Slot sinh nhánh song song nhanh hơn.',
  },
  E2E: {
    title: 'E2E (End-to-End Latency)',
    description:
      'Tổng thời gian từ lúc phát hiện điểm ngập ngừng cho tới khi hoàn tất 3 nhánh gợi ý kèm chú giải tiếng Việt sẵn sàng hiển thị.',
  },
  EnViT5: {
    title: 'EnViT5 Local (Mô hình dịch ngoại tuyến)',
    description:
      'Mô hình dịch Anh–Việt chạy cục bộ dự phòng khi Gemini Translation gặp lỗi mạng, vượt hạn mức (429) hoặc vượt ngưỡng độ trễ.',
  },
  Keyterms: {
    title: 'Deepgram Keyterms (Tối đa 25 từ ưu tiên)',
    description:
      'Danh sách tối đa 25 thuật ngữ kỹ thuật giá trị cao nhất gửi kèm kết nối Deepgram Nova-3 để tăng độ chính xác nhận dạng tên riêng và từ chuyên ngành.',
  },
  Pinned: {
    title: 'Pinned Context / Terms (Top 15 neo cố định)',
    description:
      '15 thuật ngữ và ngữ cảnh cốt lõi nhất luôn được ghim cố định ở đầu Shared Head trong suốt buổi họp để tránh bị quên khi hội thoại kéo dài.',
  },
  MTTR: {
    title: 'MTTR (Mean Time To Recovery)',
    description:
      'Thời gian trung bình (ms) để kết nối STT tự động khôi phục lại sau khi rớt mạng hoặc mất socket.',
  },
  JSONL: {
    title: 'JSONL (JSON Lines)',
    description:
      'Định dạng tệp nhật ký lưu mỗi sự kiện trên một dòng JSON riêng biệt trong local-server/session_logs/, cho phép phát lại (Replay) chính xác từng bước buổi họp.',
  },
  'Slot Tail': {
    title: 'Slot Tail (Đuôi lệnh riêng từng Slot)',
    description:
      'Phần hướng dẫn ngắn (~35 token) khác nhau ở cuối prompt cho 3 GPU Slot song song, tự động thích ứng theo 4 giai đoạn cuộc họp và điểm neo sự kiện (Fact Anchor).',
  },
  Stage: {
    title: 'Giai đoạn cuộc họp (4-Stage Auto-Router)',
    description:
      'Bộ định tuyến CPU (<1ms) tự động phân loại mạch hội thoại sang 4 giai đoạn xuyên ngành: Trình bày, Hỏi đáp, Đàm phán/Thỏa hiệp và Chốt việc dựa trên cửa sổ lưu trú (dwell window), loại nút đồ thị và chênh lệch đang mở — không cần bấm nút thủ công.',
  },
  'Silence Gate': {
    title: 'Pure Silence Gate (Cổng im lặng thuần túy)',
    description:
      'Khi cuộc nói chuyện đi ra ngoài phạm vi tài liệu đã nạp và đồ thị sống (Cosine, BM25 và quán tính chủ đề đều dưới ngưỡng), hệ thống chủ động giữ im lặng (0 nhánh) thay vì bịa câu trả lời hoặc gợi ý lạc đề.',
  },
  Change: {
    title: 'Vòng đời biến động tri thức (tag: change)',
    description:
      'Theo dõi khác biệt giữa tài liệu gốc (Doc) và thực tế cuộc họp (Live): override (giá trị mới ghi đè tài liệu cũ), gap (chênh lệch chưa thống nhất — ưu tiên truy xuất cao nhất và kích hoạt giai đoạn Đàm phán), final (đã chốt đồng thuận 2 bên — đưa vào sổ tổng kết giai đoạn Chốt việc).',
  },
  'Graph Delta': {
    title: 'Live Graph Delta (Cập nhật đồ thị Pha 2)',
    description:
      'Các nút, ý chính hoặc biến động mới rút ra chạy nền cùng Running Digest (0 MB VRAM thêm). Thay đổi được xếp hàng và chỉ gộp vào đồ thị tại mốc TURN_END để không làm rớt KV-Cache giữa lượt nói.',
  },
  Origin: {
    title: 'Nguồn gốc tri thức (Origin)',
    description:
      'Phân biệt thông tin đến từ tài liệu chuẩn bị ban đầu (doc), dữ kiện đối phương mới tiết lộ trong cuộc họp (partner_live), hay cam kết chính thức của bạn (user_commitment).',
  },
  'Sub-Graph': {
    title: 'Fact Sub-Graph (Đồ thị con mức ý chính)',
    description:
      'Mỗi nút tri thức chứa các FactItem có định danh riêng (id), phân loại ngữ nghĩa (Định nghĩa, Tính năng, Số liệu, Giới hạn, Bước, Đánh đổi) và liên kết có hướng giữa các ý để hệ thống dẫn dắt gợi ý mạch lạc từ ý vừa nói sang ý kế tiếp.',
  },
  'Fact Links': {
    title: 'Fact Links (Liên kết giữa các ý chính)',
    description:
      'Quan hệ có hướng nối một FactItem sang FactItem khác trong cùng nút hoặc sang nút khác (mở rộng, so sánh, chứng minh, dẫn tới). Khi bạn vừa nói xong một ý, GraphRetriever ưu tiên gợi ý các ý được nối trực tiếp từ ý đó.',
  },
};
