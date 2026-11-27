/**
 * One-time microphone permission helper tab (permissions.html).
 * Strict MV3 CSP: zero inline scripts.
 */

const btn = document.getElementById("btn-request-mic") as HTMLButtonElement | null;
const statusEl = document.getElementById("perm-status") as HTMLDivElement | null;

async function requestMic(): Promise<void> {
  if (!statusEl) return;
  statusEl.className = "status";
  statusEl.textContent = "Đang yêu cầu quyền truy cập Micro...";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    for (const track of stream.getTracks()) {
      track.stop();
    }
    statusEl.textContent = "Đã cấp quyền Micro thành công! Bạn có thể đóng tab này và quay lại Side Panel.";
    await chrome.runtime.sendMessage({ type: "MIC_PERMISSION_GRANTED" }).catch(() => {});
  } catch (err) {
    statusEl.className = "status err";
    const name = err instanceof Error ? err.name : "Error";
    statusEl.textContent = `Không thể cấp quyền Micro (${name}). Vui lòng cho phép trong thanh địa chỉ Chrome rồi thử lại.`;
  }
}

btn?.addEventListener("click", () => {
  void requestMic();
});
