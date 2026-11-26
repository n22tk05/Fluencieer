// Fluencieer UX/UI Prototype — MV3 Service Worker
chrome.runtime.onInstalled.addListener(() => {
  if (chrome.sidePanel && chrome.sidePanel.setPanelBehavior) {
    chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
  }
});

function forwardToMeetTab(payload, sendResponse) {
  chrome.tabs.query({ active: true, currentWindow: true }, (activeTabs) => {
    const activeTab = activeTabs?.[0];
    if (activeTab?.url?.startsWith('https://meet.google.com/') && activeTab?.id) {
      chrome.tabs.sendMessage(activeTab.id, payload, (resp) => {
        if (chrome.runtime.lastError || !resp) {
          sendResponse({ inMeet: true, ccEnabled: false, micOn: null });
        } else {
          sendResponse(resp);
        }
      });
      return;
    }

    chrome.tabs.query({ url: 'https://meet.google.com/*' }, (meetTabs) => {
      const target = meetTabs?.[0];
      if (!target?.id) {
        sendResponse({ inMeet: false, ccEnabled: false, micOn: null });
        return;
      }
      chrome.tabs.sendMessage(target.id, payload, (resp) => {
        if (chrome.runtime.lastError || !resp) {
          sendResponse({ inMeet: true, ccEnabled: false, micOn: null });
        } else {
          sendResponse(resp);
        }
      });
    });
  });
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type === 'MEET_STATUS' || message?.type === 'MEET_CAPTION') {
    chrome.runtime.sendMessage(message).catch(() => {});
    return;
  }
  if (message?.type === 'GET_ACTIVE_MEET_STATE') {
    forwardToMeetTab({ type: 'PING_MEET_DOM' }, sendResponse);
    return true;
  }
  if (message?.type === 'ENABLE_MEET_CC') {
    forwardToMeetTab({ type: 'ENABLE_MEET_CC' }, sendResponse);
    return true;
  }
});
