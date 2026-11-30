/**
 * Direct loopback WebSocket client hosted in Chrome Side Panel (FR-13).
 *
 * - Connects strictly to `ws://127.0.0.1:8765`
 * - First-frame auth: 6-char pairing code (`auth.pair`) -> 256-bit session token kept ONLY in memory
 *   (zero secrets persisted to `chrome.storage.local`)
 * - Reconnects automatically with session token + exponential backoff on transient drop
 */

import type { WsClientMsg, WsServerMsg } from "../shared/protocol";

export type WsConnectionStatus = "disconnected" | "connecting" | "connected" | "degraded";

export interface WsClientCallbacks {
  onStatusChange: (status: WsConnectionStatus, reason?: string) => void;
  onMessage: (msg: WsServerMsg) => void;
}

const DEFAULT_WS_URL = "ws://127.0.0.1:8765";
const RECONNECT_DELAYS_MS = [1000, 2000, 4000, 8000];

export class LocalWsClient {
  private readonly url: string;
  private readonly callbacks: WsClientCallbacks;

  private ws: WebSocket | null = null;
  private sessionToken: string | null = null;
  private pendingPairCode: string | null = null;
  private authenticated = false;
  private intentionalClose = false;

  private reconnectAttempt = 0;
  private reconnectTimer: number | null = null;
  private seqCounter = 0;

  constructor(callbacks: WsClientCallbacks, url = DEFAULT_WS_URL) {
    this.callbacks = callbacks;
    this.url = url;
  }

  get isConnected(): boolean {
    return this.ws !== null && this.ws.readyState === WebSocket.OPEN && this.authenticated;
  }

  nextSeq(): number {
    this.seqCounter += 1;
    return this.seqCounter;
  }

  connectAuto(): void {
    this.pendingPairCode = null;
    this.intentionalClose = false;
    this.reconnectAttempt = 0;
    this.openSocket();
  }

  connectWithPairingCode(rawCode: string): void {
    const cleaned = rawCode.trim().replace(/[-\s]/g, "").toUpperCase();
    if (cleaned.length !== 6) {
      this.callbacks.onStatusChange("disconnected", "Mã ghép nối phải gồm đúng 6 ký tự.");
      return;
    }
    this.pendingPairCode = cleaned;
    this.intentionalClose = false;
    this.reconnectAttempt = 0;
    this.openSocket();
  }

  retryNow(): void {
    this.clearReconnectTimer();
    this.intentionalClose = false;
    this.reconnectAttempt = 0;
    this.openSocket();
  }

  sendJson(msg: WsClientMsg): boolean {
    if (!this.isConnected || !this.ws) return false;
    try {
      this.ws.send(JSON.stringify(msg));
      return true;
    } catch {
      return false;
    }
  }

  sendBinary(pcm: ArrayBuffer): boolean {
    if (!this.isConnected || !this.ws) return false;
    try {
      this.ws.send(pcm);
      return true;
    } catch {
      return false;
    }
  }

  disconnect(): void {
    this.intentionalClose = true;
    this.clearReconnectTimer();
    this.authenticated = false;
    if (this.ws) {
      try {
        this.ws.close(1000, "Client disconnect");
      } catch {
        /* ignore */
      }
      this.ws = null;
    }
    this.callbacks.onStatusChange("disconnected");
  }

  private openSocket(): void {
    this.clearReconnectTimer();
    if (this.ws) {
      try {
        this.ws.onopen = null;
        this.ws.onmessage = null;
        this.ws.onclose = null;
        this.ws.onerror = null;
        this.ws.close();
      } catch {
        /* ignore */
      }
      this.ws = null;
    }

    this.authenticated = false;
    this.callbacks.onStatusChange("connecting");

    const ws = new WebSocket(this.url);
    ws.binaryType = "arraybuffer";
    this.ws = ws;

    ws.onopen = () => {
      if (this.pendingPairCode) {
        ws.send(JSON.stringify({ type: "auth.pair", code: this.pendingPairCode } satisfies WsClientMsg));
      } else if (this.sessionToken) {
        ws.send(JSON.stringify({ type: "auth.token", token: this.sessionToken } satisfies WsClientMsg));
      } else {
        ws.send(JSON.stringify({ type: "auth.auto" } satisfies WsClientMsg));
      }
    };

    ws.onmessage = (event: MessageEvent) => {
      if (typeof event.data !== "string") return;
      let parsed: WsServerMsg;
      try {
        parsed = JSON.parse(event.data) as WsServerMsg;
      } catch {
        return;
      }

      if (parsed.type === "auth.ok") {
        this.pendingPairCode = null;
        if (parsed.token) {
          this.sessionToken = parsed.token;
        }
        this.authenticated = true;
        this.reconnectAttempt = 0;
        this.callbacks.onStatusChange("connected");
      }

      this.callbacks.onMessage(parsed);
    };

    ws.onclose = (event: CloseEvent) => {
      const wasAuth = this.authenticated;
      this.authenticated = false;
      this.ws = null;

      if (this.intentionalClose) {
        this.callbacks.onStatusChange("disconnected");
        return;
      }

      if (event.code === 4401) {
        // Stale token after local-server restart -> clear token and auto-reconnect cleanly via auth.auto
        this.sessionToken = null;
        this.pendingPairCode = null;
        this.scheduleReconnect();
        return;
      }

      if (event.code === 4409) {
        this.callbacks.onStatusChange(
          "degraded",
          "Đã có một cửa sổ Fluencieer khác đang kết nối Local Server."
        );
        return;
      }

      this.callbacks.onStatusChange(
        wasAuth ? "degraded" : "disconnected",
        wasAuth
          ? "Mất kết nối Local Server — đang thử kết nối lại..."
          : "Đang chờ Fluencieer Local Server (127.0.0.1:8765)..."
      );
      this.scheduleReconnect();
    };

    ws.onerror = () => {
      /* Close handler transitions state cleanly */
    };
  }

  private scheduleReconnect(): void {
    this.clearReconnectTimer();
    const delay = RECONNECT_DELAYS_MS[Math.min(this.reconnectAttempt, RECONNECT_DELAYS_MS.length - 1)] ?? 4000;
    this.reconnectAttempt += 1;
    this.reconnectTimer = window.setTimeout(() => {
      this.openSocket();
    }, delay);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}
