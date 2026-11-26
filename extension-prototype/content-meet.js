// Fluencieer UX/UI Prototype — Live Google Meet DOM Observer (CC, Mic & Opponent Captions)
(() => {
  const SELF_LABELS = new Set(['you', 'bạn']);
  const UI_CHROME_STRINGS = new Set([
    'settings',
    'open caption settings',
    'caption settings',
    'cài đặt',
    'cài đặt phụ đề',
    'mở cài đặt phụ đề',
    'closed_caption',
    'closed_caption_off',
    'more_vert',
    'arrow_downward'
  ]);
  let lastCaption = '';
  let lastStatusKey = '';
  let statusTimer = null;

  function cleanup() {
    if (statusTimer) {
      clearInterval(statusTimer);
      statusTimer = null;
    }
    if (typeof observer !== 'undefined') {
      observer.disconnect();
    }
  }

  function safeSendMessage(payload) {
    try {
      if (typeof chrome === 'undefined' || !chrome?.runtime?.id) {
        cleanup();
        return;
      }
      const res = chrome.runtime.sendMessage(payload);
      if (res && typeof res.catch === 'function') {
        res.catch(() => {});
      }
    } catch (_err) {
      cleanup();
    }
  }

  function findCCButton() {
    const byJsname = document.querySelector('button[jsname="r8qRAd"], [role="button"][jsname="r8qRAd"]');
    if (byJsname) return byJsname;

    const candidates = document.querySelectorAll(
      'button[aria-label*="captions" i], button[aria-label*="phụ đề" i], [role="button"][aria-label*="captions" i], [role="button"][aria-label*="phụ đề" i]'
    );
    for (const el of candidates) {
      const label = (el.getAttribute('aria-label') || '').toLowerCase();
      if (label.includes('setting') || label.includes('cài đặt') || label.includes('language') || label.includes('ngôn ngữ')) {
        continue;
      }
      return el;
    }
    return null;
  }

  function findMicButton() {
    return document.querySelector(
      'button[jsname="BOHaEe"], button[data-is-muted], [role="button"][data-is-muted], button[aria-label*="microphone" i], button[aria-label*="micrô" i]'
    );
  }

  function detectInMeetCall() {
    if (window.location.hostname !== 'meet.google.com') return false;
    return Boolean(findMicButton() || findCCButton() || /^\/[a-z]{3}-[a-z]{4}-[a-z]{3}/i.test(window.location.pathname));
  }

  function detectCCEnabled() {
    const ccBtn = findCCButton();
    if (ccBtn) {
      if (ccBtn.getAttribute('aria-pressed') === 'true') return true;
      const label = (ccBtn.getAttribute('aria-label') || '').toLowerCase();
      if (label.includes('turn off') || label.includes('tắt') || label.includes('hide') || label.includes('ẩn')) return true;
      if (label.includes('turn on') || label.includes('bật') || label.includes('show')) return false;
    }
    const region = document.querySelector(
      '[role="region"][aria-label*="Captions" i], [role="region"][aria-label*="Phụ đề" i], div[jsname="dsyhDe"], .a4cQT, .iOzk7'
    );
    if (!region) return false;
    const rect = region.getBoundingClientRect();
    return rect.height > 0 && rect.width > 0;
  }

  function detectMicOn() {
    const micBtn = findMicButton();
    if (!micBtn) return null;
    if (micBtn.hasAttribute('data-is-muted')) {
      return micBtn.getAttribute('data-is-muted') !== 'true';
    }
    const label = (micBtn.getAttribute('aria-label') || '').toLowerCase();
    if (label.includes('turn off') || label.includes('tắt')) return true;
    if (label.includes('turn on') || label.includes('bật')) return false;
    return null;
  }

  function getStatus() {
    return {
      inMeet: detectInMeetCall(),
      ccEnabled: detectCCEnabled(),
      micOn: detectMicOn()
    };
  }

  function pushStatusIfChanged(force = false) {
    try {
      const st = getStatus();
      const key = `${st.inMeet}|${st.ccEnabled}|${st.micOn}`;
      if (!force && key === lastStatusKey) return;
      lastStatusKey = key;
      safeSendMessage({
        type: 'MEET_STATUS',
        ...st,
        ts: Date.now()
      });
    } catch (_err) {
      // Ignore transient DOM mutation errors
    }
  }

  function scanCaptions() {
    try {
      const captionRegion = document.querySelector(
        '[role="region"][aria-label*="Captions" i], [role="region"][aria-label*="Phụ đề" i], div[jsname="dsyhDe"], .a4cQT'
      );
      if (!captionRegion) return;

      const blocks = captionRegion.querySelectorAll('.nMcdL, [jsname="tgaKEf"], div');
      for (const block of blocks) {
        if (block.closest('button, [role="button"]') || block.querySelector('button, [role="button"], i, svg')) {
          continue;
        }
        const text = block.innerText?.trim();
        if (!text || text === lastCaption) continue;
        const lines = text.split('\n').map((l) => l.trim()).filter(Boolean);
        if (lines.length < 2) continue;

        const speakerLower = lines[0].toLowerCase();
        if (SELF_LABELS.has(speakerLower) || UI_CHROME_STRINGS.has(speakerLower)) continue;

        const utterance = lines.slice(1).join(' ');
        if (!utterance || utterance === lastCaption) continue;
        if (UI_CHROME_STRINGS.has(utterance.toLowerCase())) continue;
        lastCaption = utterance;

        safeSendMessage({
          type: 'MEET_CAPTION',
          speaker: lines[0],
          text: utterance,
          ts: Date.now()
        });
      }
    } catch (_err) {
      // Ignore transient DOM mutation errors
    }
  }

  const observer = new MutationObserver(() => {
    pushStatusIfChanged(false);
    scanCaptions();
  });

  if (document.body) {
    observer.observe(document.body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['aria-pressed', 'aria-label', 'data-is-muted', 'class', 'style'],
      characterData: true
    });
  }

  statusTimer = setInterval(() => pushStatusIfChanged(false), 800);

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === 'PING_MEET_DOM') {
      const st = getStatus();
      lastStatusKey = `${st.inMeet}|${st.ccEnabled}|${st.micOn}`;
      sendResponse(st);
      return;
    }
    if (msg?.type === 'ENABLE_MEET_CC') {
      const ccBtn = findCCButton();
      if (ccBtn && !detectCCEnabled()) {
        ccBtn.click();
        setTimeout(() => pushStatusIfChanged(true), 300);
        sendResponse({ clicked: true });
      } else {
        sendResponse({ clicked: false, ccEnabled: detectCCEnabled() });
      }
    }
  });
})();
