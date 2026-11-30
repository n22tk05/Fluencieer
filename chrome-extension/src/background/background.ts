/**
 * Stateless MV3 Service Worker (background.ts).
 *
 * Responsibilities:
 * - Enable Side Panel on extension action click
 * - Bind strictly to the active Google Meet tab (never blind meetTabs[0]),
 *   exposing meetTabCount for 1-click rebind when multiple Meet tabs are open
 * - Relay Alt+1/2/3 chrome.commands -> KEY_RELAY to Side Panel
 * - Forward BRANCHES_VISIBLE / VAD_SPEECH_END from Side Panel -> bound Meet tab
 * - Notify Side Panel on bound Meet tab close (triggers FR-15 session.end)
 * - Open permissions.html once when Side Panel requests mic permission
 */

import type { ExtensionMsg } from "../shared/protocol";

const MEET_URL_PREFIX = "https://meet.google.com/";
const BOUND_TAB_KEY = "boundMeetTabId";

let boundMeetTabId: number | null = null;

async function loadBoundTabId(): Promise<number | null> {
  if (boundMeetTabId !== null) return boundMeetTabId;
  try {
    const res = await chrome.storage.session.get(BOUND_TAB_KEY);
    const val = res[BOUND_TAB_KEY];
    boundMeetTabId = typeof val === "number" ? val : null;
  } catch {
    boundMeetTabId = null;
  }
  return boundMeetTabId;
}

async function setBoundTabId(tabId: number | null): Promise<void> {
  boundMeetTabId = tabId;
  try {
    if (tabId === null) {
      await chrome.storage.session.remove(BOUND_TAB_KEY);
    } else {
      await chrome.storage.session.set({ [BOUND_TAB_KEY]: tabId });
    }
  } catch {
    /* ignore session storage errors */
  }
}

chrome.sidePanel
  .setPanelBehavior({ openPanelOnActionClick: true })
  .catch(() => {
    /* ignore on older Chrome */
  });

function isMeetUrl(url?: string): boolean {
  return typeof url === "string" && url.startsWith(MEET_URL_PREFIX);
}

async function listMeetTabs(): Promise<chrome.tabs.Tab[]> {
  return chrome.tabs.query({ url: `${MEET_URL_PREFIX}*` });
}

async function resolveActiveMeetTab(): Promise<{
  tabId: number | null;
  meetTabCount: number;
}> {
  await loadBoundTabId();
  const meetTabs = await listMeetTabs();
  const count = meetTabs.length;

  // Prefer the currently active Meet tab in the focused window
  const activeTabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
  const activeTab = activeTabs[0];
  if (activeTab?.id !== undefined && isMeetUrl(activeTab.url)) {
    await setBoundTabId(activeTab.id);
    return { tabId: activeTab.id, meetTabCount: count };
  }

  // Keep existing bound tab if it is still open
  if (boundMeetTabId !== null && meetTabs.some((t) => t.id === boundMeetTabId)) {
    return { tabId: boundMeetTabId, meetTabCount: count };
  }

  // If exactly one Meet tab exists, bind to it; if multiple exist, require explicit active tab / rebind
  if (count === 1 && meetTabs[0]?.id !== undefined) {
    await setBoundTabId(meetTabs[0].id);
    return { tabId: meetTabs[0].id, meetTabCount: count };
  }

  await setBoundTabId(null);
  return { tabId: null, meetTabCount: count };
}

function safeSendToRuntime(msg: ExtensionMsg): void {
  chrome.runtime.sendMessage(msg).catch(() => {
    /* Side panel may not be open */
  });
}

function safeSendToBoundTab(msg: ExtensionMsg): void {
  if (boundMeetTabId === null) return;
  chrome.tabs.sendMessage(boundMeetTabId, msg).catch(() => {
    /* Tab may have navigated or closed */
  });
}

chrome.commands.onCommand.addListener((command) => {
  const map: Record<string, 1 | 2 | 3> = {
    "lock-branch-1": 1,
    "lock-branch-2": 2,
    "lock-branch-3": 3,
  };
  const branchIndex = map[command];
  if (branchIndex !== undefined) {
    safeSendToRuntime({
      type: "KEY_RELAY",
      payload: { branchIndex, source: "chrome_command" },
    });
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  void (async () => {
    const currentBound = await loadBoundTabId();
    if (currentBound !== null && tabId === currentBound) {
      await setBoundTabId(null);
      await chrome.storage.session.clear().catch(() => {});
      safeSendToRuntime({
        type: "MEET_TAB_CLOSED",
        payload: { tabId },
      });
    }
  })();
});

chrome.tabs.onActivated.addListener(async ({ tabId }) => {
  try {
    const tab = await chrome.tabs.get(tabId);
    if (isMeetUrl(tab.url)) {
      const currentBound = await loadBoundTabId();
      // Only auto-bind if nothing was bound yet; otherwise refresh real state from bound tab
      if (currentBound === null) {
        await setBoundTabId(tabId);
      }
      safeSendToBoundTab({ type: "QUERY_MEET_STATE" });
    }
  } catch {
    /* ignore transient tab lookup error */
  }
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status !== "complete" || !isMeetUrl(tab.url)) return;
  void (async () => {
    const currentBound = await loadBoundTabId();
    if (currentBound === null || currentBound === tabId) {
      await setBoundTabId(tabId);
      chrome.tabs.sendMessage(tabId, { type: "QUERY_MEET_STATE" } satisfies ExtensionMsg).catch(() => {});
    }
  })();
});

chrome.runtime.onMessage.addListener((rawMsg: ExtensionMsg, sender, sendResponse) => {
  const senderTabId = sender.tab?.id;

  // Content script -> Side Panel (strictly filter to bound Meet tab; never hijack across multiple tabs)
  if (rawMsg.type === "MEET_STATE" && senderTabId !== undefined) {
    void (async () => {
      const currentBound = await loadBoundTabId();
      const meetTabs = await listMeetTabs();
      if (currentBound === null) {
        if (meetTabs.length <= 1 || sender.tab?.active) {
          await setBoundTabId(senderTabId);
        } else {
          return;
        }
      } else if (senderTabId !== currentBound) {
        return;
      }
      safeSendToRuntime({
        type: "MEET_STATE",
        payload: {
          ...rawMsg.payload,
          tabId: senderTabId,
          meetTabCount: meetTabs.length,
        },
      });
    })();
    return false;
  }

  if (
    (rawMsg.type === "CAPTION_UPDATE" || rawMsg.type === "MEET_SPEECH_ACTIVITY") &&
    senderTabId !== undefined
  ) {
    void (async () => {
      const currentBound = await loadBoundTabId();
      if (currentBound === senderTabId) {
        safeSendToRuntime(rawMsg);
      }
    })();
    return false;
  }

  if (rawMsg.type === "KEY_RELAY" && senderTabId !== undefined) {
    void (async () => {
      const currentBound = await loadBoundTabId();
      if (currentBound === null || senderTabId === currentBound) {
        safeSendToRuntime(rawMsg);
      }
    })();
    return false;
  }

  // Side Panel -> Content Script
  if (
    rawMsg.type === "BRANCHES_VISIBLE" ||
    rawMsg.type === "VAD_SPEECH_START" ||
    rawMsg.type === "VAD_SPEECH_END"
  ) {
    void loadBoundTabId().then(() => safeSendToBoundTab(rawMsg));
    return false;
  }

  if (rawMsg.type === "QUERY_MEET_STATE") {
    void (async () => {
      const { tabId, meetTabCount } = await resolveActiveMeetTab();
      if (tabId !== null) {
        try {
          await chrome.tabs.sendMessage(tabId, { type: "QUERY_MEET_STATE" });
        } catch {
          // Content script was not injected yet (Meet tab opened before extension load/reload) -> inject live without F5!
          try {
            await chrome.scripting.executeScript({
              target: { tabId },
              files: ["content-meet.js"],
            });
            await new Promise((r) => setTimeout(r, 150));
            await chrome.tabs.sendMessage(tabId, { type: "QUERY_MEET_STATE" }).catch(() => {});
          } catch {
            /* ignore if tab navigated away */
          }
        }
      } else {
        safeSendToRuntime({
          type: "MEET_STATE",
          payload: {
            inMeeting: false,
            micMuted: true,
            ccEnabled: false,
            domDrift: false,
            meetTabCount,
          },
        });
      }
      sendResponse({ ok: true, tabId, meetTabCount });
    })();
    return true;
  }

  if (rawMsg.type === "REBIND_MEET_TAB") {
    void (async () => {
      const prevBound = await loadBoundTabId();
      const activeTabs = await chrome.tabs.query({ active: true, lastFocusedWindow: true });
      const activeTab = activeTabs[0];
      if (activeTab?.id !== undefined && isMeetUrl(activeTab.url)) {
        if (prevBound !== null && prevBound !== activeTab.id) {
          chrome.tabs
            .sendMessage(prevBound, { type: "BRANCHES_VISIBLE", payload: { visible: false } } satisfies ExtensionMsg)
            .catch(() => {});
        }
        await setBoundTabId(activeTab.id);
        safeSendToBoundTab({ type: "QUERY_MEET_STATE" });
        sendResponse({ ok: true, tabId: activeTab.id });
      } else {
        sendResponse({ ok: false });
      }
    })();
    return true;
  }

  if (rawMsg.type === "REQUEST_MIC_PERMISSION") {
    const url = chrome.runtime.getURL("permissions.html");
    chrome.tabs.create({ url, active: true }).catch(() => {
      /* ignore */
    });
    return false;
  }

  if (rawMsg.type === "MIC_PERMISSION_GRANTED") {
    safeSendToRuntime(rawMsg);
    return false;
  }

  return false;
});
