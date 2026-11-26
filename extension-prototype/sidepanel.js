(() => {
  const BRANCHES = [
    {
      id: 1,
      en: 'clarify the exact project scope today',
      vi: 'làm rõ phạm vi chính xác của dự án hôm nay',
      ipa: '/ˈklær.ɪ.faɪ ði ɪɡˈzækt ˈprɒdʒ.ekt skəʊp təˈdeɪ/'
    },
    {
      id: 2,
      en: 'update the backend implementation status now',
      vi: 'cập nhật ngay tiến độ triển khai backend',
      ipa: '/ʌpˈdeɪt ðə ˈbæk.end ˌɪm.plɪ.menˈteɪ.ʃən ˈsteɪ.təs naʊ/'
    },
    {
      id: 3,
      en: 'resolve the current API bottleneck quickly',
      vi: 'giải quyết nhanh nút thắt API hiện tại',
      ipa: '/rɪˈzɒlv ðə ˈkʌr.ənt ˌeɪ.piːˈaɪ ˈbɒt.əl.nek ˈkwɪk.li/'
    }
  ];

  const FOLLOWUP_BRANCHES = [
    {
      id: 1,
      en: 'before Friday\'s architecture review meeting',
      vi: 'trước buổi đánh giá kiến trúc thứ Sáu',
      ipa: '/bɪˈfɔːr ˈfraɪ.deɪz ˈɑː.kɪ.tek.tʃər rɪˈvjuː ˈmiː.tɪŋ/'
    },
    {
      id: 2,
      en: 'with the core backend engineering team',
      vi: 'cùng đội kỹ thuật backend nòng cốt',
      ipa: '/wɪð ðə kɔːr ˈbæk.end ˌen.dʒɪˈnɪə.rɪŋ tiːm/'
    },
    {
      id: 3,
      en: 'to prevent any further timeline slippage',
      vi: 'để tránh trễ thêm tiến độ chung',
      ipa: '/tə prɪˈvent ˈen.i ˈfɜː.ðər ˈtaɪm.laɪn ˈslɪp.ɪdʒ/'
    }
  ];

  const state = {
    step: 'prep',         // 'prep' | 'listen' | 'speak'
    speakMode: 'pause',   // 'loading' | 'pause' | 'locked' | 'voice' | 'offscript' | 'fluent'
    inMeet: false,
    ccEnabled: false,
    liveMeetDetected: false,
    micOn: false,
    networkLost: false,
    docImported: false,
    importFeedback: null, // { ok: boolean, msg: string }
    docName: '',
    githubUrl: '',
    githubImported: false,
    githubFeedback: null, // { ok: boolean, msg: string }
    vocab: [],
    dropdownOpen: false,
    lockedId: null,
    spokenPrefix: 'We need to',
    isFollowup: false,
    hasPlayedOpponentStream: false,
    liveSpeaker: 'Sarah (Đối phương)',
    liveCaption: '"Could you share where we are with the backend timeline and whether any risks might affect next week\'s milestone?"',
    liveTranslation: 'Bạn có thể chia sẻ tiến độ backend hiện tại và liệu có rủi ro nào ảnh hưởng tới mốc tuần tới không?'
  };

  const els = {
    tabs: document.getElementById('proto-tabs'),
    networkBtn: document.getElementById('toggle-network-btn'),
    networkBanner: document.getElementById('network-banner'),
    retryNetworkBtn: document.getElementById('retry-network-btn'),
    globalMicBtn: document.getElementById('global-mic-btn'),
    globalMicLabel: document.getElementById('global-mic-label'),
    micToast: document.getElementById('mic-toast'),
    micToastText: document.getElementById('mic-toast-text'),
    panelBody: document.getElementById('panel-body'),
    footerHint: document.getElementById('footer-hint')
  };

  let toastTimer = null;
  let streamTimer = null;
  let loadingTimer = null;

  function triggerBranchLoading(durationMs = 500) {
    if (loadingTimer) {
      clearTimeout(loadingTimer);
      loadingTimer = null;
    }
    state.speakMode = 'loading';
    render();
    loadingTimer = setTimeout(() => {
      loadingTimer = null;
      if (state.step === 'speak' && state.speakMode === 'loading') {
        state.speakMode = 'pause';
        render();
      }
    }, durationMs);
  }

  function stopOpponentStream() {
    if (streamTimer) {
      clearInterval(streamTimer);
      streamTimer = null;
    }
  }

  function startOpponentStream() {
    stopOpponentStream();
    const sample =
      'Could you walk us through the backend timeline, clarify any bottleneck on the API integration, and confirm whether we can hit next week\'s milestone?';
    const words = sample.split(' ');
    let idx = 0;
    state.liveSpeaker = 'Sarah (Đối phương)';
    state.liveCaption = '"..."';
    state.liveTranslation = 'Đang ổn định phụ đề 400–600ms để dịch theo ngữ cảnh...';
    const targetEl = document.getElementById('opponent-text-live');
    const transEl = document.getElementById('opponent-vi-live');
    if (targetEl) targetEl.textContent = '"..."';
    if (transEl) transEl.textContent = state.liveTranslation;

    streamTimer = setInterval(() => {
      if (state.step !== 'listen' || idx >= words.length) {
        stopOpponentStream();
        if (state.step === 'listen') {
          state.liveTranslation =
            'Bạn có thể trình bày tiến độ backend, làm rõ nút thắt tích hợp API và xác nhận khả năng đạt mốc tuần tới không?';
          const tEl = document.getElementById('opponent-vi-live');
          if (tEl) tEl.textContent = state.liveTranslation;
        }
        const btn = document.getElementById('stream-demo-btn');
        if (btn) btn.textContent = 'Thử stream';
        return;
      }
      idx += 1;
      state.liveCaption = `"${words.slice(0, idx).join(' ')}"`;
      const el = document.getElementById('opponent-text-live');
      if (el) el.textContent = state.liveCaption;
    }, 115);
  }

  function showToast(text, isOn = true) {
    els.micToast.className = `mic-toast ${isOn ? 'on' : 'off'}`;
    els.micToastText.textContent = text;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      els.micToast.classList.add('hidden');
    }, 2200);
  }

  function setMic(isOn, notify = true) {
    const changed = state.micOn !== isOn;
    state.micOn = isOn;
    els.globalMicBtn.className = `mic-modal-pill ${isOn ? 'on' : 'off'}`;
    els.globalMicLabel.textContent = isOn ? 'Mic: Đang bật' : 'Mic: Đang tắt';
    if (notify) {
      showToast(isOn ? 'Micro đang bật — sẵn sàng lắng nghe' : 'Micro đang tắt', isOn);
    }
    // Auto-switch between Step 2 (Nghe) and Step 3 (Ngắt & Nói) when in an active session
    if (changed && state.step !== 'prep') {
      if (isOn && state.step === 'listen') {
        setStep('speak');
      } else if (!isOn && state.step === 'speak') {
        state.speakMode = 'pause';
        state.lockedId = null;
        setStep('listen');
      }
    }
  }

  function endMeetingSession() {
    state.speakMode = 'pause';
    state.lockedId = null;
    state.docImported = false;
    state.importFeedback = null;
    state.docName = '';
    state.githubUrl = '';
    state.githubImported = false;
    state.githubFeedback = null;
    state.vocab = [];
    state.dropdownOpen = false;
    state.liveCaption = '"Could you share where we are with the backend timeline and whether any risks might affect next week\'s milestone?"';
    state.liveTranslation = 'Bạn có thể chia sẻ tiến độ backend hiện tại và liệu có rủi ro nào ảnh hưởng tới mốc tuần tới không?';
    setMic(false, false);
    setStep('prep');
    showToast('Đã kết thúc phiên & xóa sạch dữ liệu tạm', false);
  }

  function setStep(step) {
    state.step = step;
    if (!state.liveMeetDetected) {
      if (step === 'listen') setMic(false, false);
      else if (step === 'speak') setMic(true, true);
    }
    els.tabs.querySelectorAll('.proto-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.step === step);
    });
    if (step === 'speak' && state.speakMode === 'pause') {
      triggerBranchLoading(450);
      return;
    }
    render();
    if (step === 'listen' && !state.hasPlayedOpponentStream) {
      state.hasPlayedOpponentStream = true;
      startOpponentStream();
    }
  }

  function extractKeywords(text) {
    const words = text
      .split(/[\s,;.\n]+/)
      .map((w) => w.trim())
      .filter((w) => w.length >= 3);
    const unique = [...new Set(words)];
    return unique.slice(0, 6);
  }

  function handleImport(name, rawText) {
    const clean = (rawText || '').trim();
    if (!clean) {
      state.docImported = false;
      state.importFeedback = {
        ok: false,
        msg: 'Nạp thất bại: Tệp trống hoặc chưa có nội dung văn bản.'
      };
      render();
      return;
    }
    state.docImported = true;
    state.docName = name || 'meeting-notes.txt';
    state.vocab = extractKeywords(clean);
    if (state.vocab.length === 0) state.vocab = ['scope', 'bottleneck', 'milestone'];
    state.importFeedback = {
      ok: true,
      msg: `Đã nạp thành công "${state.docName}" (${state.vocab.length} từ vựng)`
    };
    render();
  }

  function syncFromActiveMeet(notifyMicChange = false) {
    if (typeof chrome === 'undefined' || !chrome.runtime) return;
    chrome.runtime.sendMessage({ type: 'GET_ACTIVE_MEET_STATE' }, (resp) => {
      if (chrome.runtime.lastError || !resp) return;
      const changed =
        state.liveMeetDetected !== Boolean(resp.inMeet) ||
        state.ccEnabled !== Boolean(resp.ccEnabled) ||
        (typeof resp.micOn === 'boolean' && resp.micOn !== state.micOn);

      state.liveMeetDetected = Boolean(resp.inMeet);
      state.inMeet = Boolean(resp.inMeet);
      state.ccEnabled = Boolean(resp.ccEnabled);
      if (typeof resp.micOn === 'boolean' && resp.micOn !== state.micOn) {
        setMic(resp.micOn, notifyMicChange);
      }
      if (changed) render();
    });
  }

  function renderPrep() {
    els.footerHint.textContent = state.liveMeetDetected
      ? 'Đã kết nối tab Google Meet'
      : 'Chưa thấy tab Meet (đang chạy mô phỏng)';
    const canStart = state.inMeet && state.ccEnabled;

    const ccAlert = state.inMeet && !state.ccEnabled
      ? `<div class="import-status err" style="margin-top:0; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center; gap:6px;">
           <span>Google Meet chưa bật Phụ đề CC.</span>
           ${state.liveMeetDetected ? '<button class="btn-mini" id="enable-cc-meet-btn">Bật CC ngay</button>' : ''}
         </div>`
      : '';

    els.panelBody.innerHTML = `
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <div class="card-title" style="margin-bottom:0;">1. Kết nối Google Meet &amp; Phụ đề CC</div>
          <button class="btn-mini" id="refresh-meet-btn" title="Kiểm tra lại tab Google Meet">Kiểm tra</button>
        </div>
        <div class="gate-row">
          <button class="gate-chip ${state.inMeet ? 'ready' : 'missing'}" id="toggle-meet-btn">
            ${state.inMeet ? 'Google Meet: Sẵn sàng' : 'Google Meet: Chưa mở'}
          </button>
          <button class="gate-chip ${state.ccEnabled ? 'ready' : 'missing'}" id="toggle-cc-btn">
            ${state.ccEnabled ? 'Phụ đề CC: Đang bật' : 'Phụ đề CC: Chưa bật'}
          </button>
        </div>
        ${ccAlert}

        <div class="card-title" style="margin-top:6px;">Tài liệu cuộc họp (Tùy chọn)</div>
        <div class="dropzone">
          <div style="font-weight:600; margin-bottom:4px;">Thêm tệp .txt / .md hoặc dán nội dung</div>
          <div style="font-size:11.5px; color:var(--text-muted);">Có thể bỏ qua nếu vào họp gấp</div>
          <div class="dropzone-actions">
            <label class="btn-mini" style="cursor:pointer;">
              Chọn tệp (.txt/.md)
              <input type="file" id="doc-file-input" accept=".txt,.md" style="display:none;" />
            </label>
            <button class="btn-mini" id="sample-ok-btn">Thử nạp mẫu</button>
            <button class="btn-mini" id="sample-fail-btn">Thử lỗi rỗng</button>
          </div>
        </div>
        <textarea class="paste-area" id="doc-paste-area" placeholder="Hoặc dán ghi chú cuộc họp tại đây..."></textarea>
        <button class="btn-mini" id="paste-import-btn" style="width:100%;">Nạp văn bản đã dán</button>
        ${state.importFeedback ? `<div class="import-status ${state.importFeedback.ok ? 'ok' : 'err'}">${state.importFeedback.msg}</div>` : ''}

        <div class="github-box">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-size:11.5px; font-weight:700; color:var(--accent-indigo);">Ngữ cảnh Ticket GitHub (Tùy chọn)</span>
            <span class="badge-local">Local Server + Keychain</span>
          </div>
          <div class="github-row">
            <input class="vocab-input" id="github-ticket-input" type="text" value="${state.githubUrl}" placeholder="owner/repo#42 hoặc URL Issue/PR" />
            <button class="btn-mini" id="github-fetch-btn">Lấy ngữ cảnh</button>
          </div>
          <div class="github-meta">
            <span>Lọc code/URL trước khi nạp Pinned Prefix &lt;= 512 tokens</span>
            <button class="btn-mini" id="github-sample-btn" style="padding:2px 7px; font-size:11px;">Thử ticket mẫu</button>
          </div>
          ${state.githubFeedback ? `<div class="import-status ${state.githubFeedback.ok ? 'ok' : 'err'}">${state.githubFeedback.msg}</div>` : ''}
        </div>
      </div>

      <button class="btn-primary" id="start-meeting-btn" ${canStart ? '' : 'disabled'}>
        ${canStart ? 'Vào cuộc họp (Sang bước Nghe)' : 'Yêu cầu mở Google Meet và bật Phụ đề CC'}
      </button>
    `;

    document.getElementById('refresh-meet-btn').onclick = () => syncFromActiveMeet();

    const enableCCBtn = document.getElementById('enable-cc-meet-btn');
    if (enableCCBtn && typeof chrome !== 'undefined' && chrome.runtime) {
      enableCCBtn.onclick = () => {
        chrome.runtime.sendMessage({ type: 'ENABLE_MEET_CC' }, () => {
          setTimeout(syncFromActiveMeet, 350);
        });
      };
    }

    document.getElementById('toggle-meet-btn').onclick = () => {
      state.inMeet = !state.inMeet;
      render();
    };
    document.getElementById('toggle-cc-btn').onclick = () => {
      state.ccEnabled = !state.ccEnabled;
      render();
    };

    document.getElementById('doc-file-input').onchange = (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      if (!/\.(txt|md)$/i.test(file.name)) {
        state.docImported = false;
        state.importFeedback = {
          ok: false,
          msg: `Nạp thất bại: "${file.name}" không phải tệp .txt hoặc .md.`
        };
        render();
        return;
      }
      const reader = new FileReader();
      reader.onload = () => handleImport(file.name, String(reader.result || ''));
      reader.readAsText(file, 'utf-8');
    };

    document.getElementById('sample-ok-btn').onclick = () => {
      handleImport('weekly-sync.md', 'scope bottleneck milestone backend timeline release');
    };
    document.getElementById('sample-fail-btn').onclick = () => {
      handleImport('empty.txt', '');
    };
    document.getElementById('paste-import-btn').onclick = () => {
      const txt = document.getElementById('doc-paste-area').value;
      handleImport('ghi-chu-dan-tay.txt', txt);
    };

    const fetchGithubTicket = (rawVal) => {
      const val = (rawVal || '').trim();
      state.githubUrl = val;
      if (!val || (!val.includes('#') && !val.includes('github.com'))) {
        state.githubImported = false;
        state.githubFeedback = {
          ok: false,
          msg: 'URL/mã ticket không hợp lệ. Ví dụ: acme/fluencieer#42'
        };
        render();
        return;
      }
      const ticketVocab = ['API bottleneck', 'payment queue', 'deadline', 'hotfix', 'rollout'];
      ticketVocab.forEach((kw) => {
        if (!state.vocab.includes(kw)) state.vocab.push(kw);
      });
      state.githubImported = true;
      state.githubFeedback = {
        ok: true,
        msg: `Đã nạp ticket (${val}) — 312 tokens vào Pinned Prefix + ${ticketVocab.length} từ khóa`
      };
      render();
    };

    document.getElementById('github-fetch-btn').onclick = () => {
      const val = document.getElementById('github-ticket-input').value;
      fetchGithubTicket(val);
    };
    document.getElementById('github-sample-btn').onclick = () => {
      fetchGithubTicket('acme/backend-core#148');
    };
    const startBtn = document.getElementById('start-meeting-btn');
    if (startBtn) {
      startBtn.onclick = () => setStep('listen');
    }
  }

  function renderListen() {
    els.footerHint.textContent = state.ccEnabled
      ? 'Đang lắng nghe phụ đề đối phương'
      : 'Phụ đề CC trên Meet đang tắt';
    const docLabel = state.docImported
      ? `${state.docName} (${state.vocab.length} từ vựng)`
      : `Từ vựng cuộc họp (${state.vocab.length} từ)`;

    const ccWarn = !state.ccEnabled
      ? `<div class="import-status err" style="margin-top:0;">Phụ đề CC trên Google Meet đang tắt — vui lòng bật lại để đọc lời đối phương.</div>`
      : '';

    els.panelBody.innerHTML = `
      ${ccWarn}
      <div class="doc-dropdown">
        <button class="doc-dropdown-trigger" id="doc-dropdown-btn">
          <span>${docLabel}</span>
          <span>${state.dropdownOpen ? '▴' : '▾'}</span>
        </button>
        <div class="doc-dropdown-menu ${state.dropdownOpen ? '' : 'hidden'}" id="doc-dropdown-menu">
          ${state.vocab.length > 0
            ? `<div class="vocab-chips">${state.vocab.map((w, i) => `<span class="vocab-chip" data-idx="${i}">${w} ×</span>`).join('')}</div>`
            : `<span style="font-size:11.5px; color:var(--text-muted);">Chưa có từ vựng ghim.</span>`}
          <div class="vocab-add-row">
            <input class="vocab-input" id="listen-vocab-input" type="text" placeholder="Thêm từ vựng giữa họp..." />
            <button class="btn-mini" id="listen-vocab-add">+ Thêm</button>
          </div>
          <div style="margin-top:8px; padding-top:7px; border-top:1px solid var(--border); display:flex; justify-content:flex-end;">
            <button class="btn-mini" id="end-session-btn" style="color:var(--err); border-color:var(--err-border);">Kết thúc phiên</button>
          </div>
        </div>
      </div>

      <div class="card opponent-card">
        <div class="opponent-speaker">${state.liveSpeaker}</div>
        <div class="opponent-text" id="opponent-text-live">${state.liveCaption}</div>
        <div class="opponent-trans">
          <div class="opponent-trans-badge">Dịch ngữ cảnh dự án (100% cục bộ · Qwen2.5)</div>
          <div class="opponent-trans-text" id="opponent-vi-live">${state.liveTranslation}</div>
        </div>
      </div>

      <div class="empty-calm">
        Đối phương đang nói
      </div>
    `;

    document.getElementById('doc-dropdown-btn').onclick = () => {
      state.dropdownOpen = !state.dropdownOpen;
      render();
    };
    els.panelBody.querySelectorAll('.vocab-chip').forEach((chip) => {
      chip.onclick = () => {
        state.vocab.splice(Number(chip.dataset.idx), 1);
        render();
      };
    });
    const addBtn = document.getElementById('listen-vocab-add');
    const addInput = document.getElementById('listen-vocab-input');
    const addWord = () => {
      const w = addInput.value.trim();
      if (w && !state.vocab.includes(w)) {
        state.vocab.push(w);
        render();
      }
    };
    if (addBtn) addBtn.onclick = addWord;
    if (addInput) {
      addInput.onkeydown = (e) => {
        if (e.key === 'Enter') addWord();
      };
    }
    const endBtn = document.getElementById('end-session-btn');
    if (endBtn) endBtn.onclick = () => endMeetingSession();
  }

  function renderSpeak() {
    const mode = state.speakMode;
    const activeBranches = state.isFollowup ? FOLLOWUP_BRANCHES : BRANCHES;
    let bodyContent = '';

    if (mode === 'loading') {
      els.footerHint.textContent = 'Đang tạo gợi ý...';
      bodyContent = `
        <div class="script-surface">
          <div class="spoken-line">${state.spokenPrefix}</div>
          <div class="suggest-loading">
            <div class="loading-label">
              <span class="loading-spinner"></span>
              <span>Đang tổng hợp gợi ý...</span>
            </div>
            <div class="skeleton-rail">
              <div class="skeleton-item">
                <div class="skeleton-line" style="width:78%;"></div>
                <div class="skeleton-line sub"></div>
              </div>
              <div class="skeleton-item">
                <div class="skeleton-line" style="width:86%;"></div>
                <div class="skeleton-line sub" style="width:52%;"></div>
              </div>
              <div class="skeleton-item">
                <div class="skeleton-line" style="width:72%;"></div>
                <div class="skeleton-line sub" style="width:44%;"></div>
              </div>
            </div>
          </div>
        </div>
      `;
    } else if (mode === 'fluent') {
      els.footerHint.textContent = 'Đang nói trôi chảy — giữ im lặng';
      bodyContent = `
        <div class="empty-calm">
          Đang nói trôi chảy — giao diện tự ẩn để không làm phân tâm.
        </div>
      `;
    } else if (mode === 'locked' || mode === 'voice') {
      const branch = activeBranches.find((b) => b.id === (state.lockedId || 3)) || activeBranches[2];
      els.footerHint.textContent = mode === 'voice' ? 'Tự khớp theo giọng nói' : `Đã chốt nhánh [${branch.id}]`;
      bodyContent = `
        <div class="script-surface">
          <div class="spoken-line">
            ${state.spokenPrefix} <span class="spoken-added">${branch.en}</span>
          </div>
          <div class="locked-detail">
            <div style="font-weight:700; color:var(--accent-indigo);">
              ${mode === 'voice' ? `Tự khớp giọng nói với nhánh [${branch.id}]` : `Đã chọn nhánh [${branch.id}]`}
            </div>
            <div class="locked-ipa">${branch.ipa}</div>
            <div style="color:var(--text-sub); margin-bottom:7px;">${branch.vi}</div>
            <button class="btn-mini" id="next-pause-btn">Gợi ý tiếp</button>
          </div>
        </div>
      `;
    } else {
      const isOffscript = mode === 'offscript';
      els.footerHint.textContent = isOffscript ? 'Ngoài nhánh — tự làm mờ gợi ý' : 'Bấm 1, 2, 3 hoặc nói tiếp để tự khớp';
      bodyContent = `
        <div class="script-surface">
          <div class="spoken-line">
            ${state.spokenPrefix} ${isOffscript ? '<span class="spoken-added">prioritize</span>' : ''}
          </div>
          <div class="branch-list ${isOffscript ? 'dimmed' : ''}">
            ${activeBranches.map((b) => `
              <div class="branch-option" data-branch="${b.id}">
                <div class="branch-en">
                  <span class="branch-key">${b.id}</span>
                  <span>${b.en}</span>
                </div>
                <div class="branch-vi-sub">${b.vi}</div>
              </div>
            `).join('')}
          </div>
        </div>
      `;
    }

    els.panelBody.innerHTML = `
      <div class="card" style="padding:8px 10px;">
        <div class="speak-controls">
          <button class="btn-mini ${mode === 'loading' ? 'active' : ''}" data-mode="loading">Đang tải</button>
          <button class="btn-mini ${mode === 'pause' ? 'active' : ''}" data-mode="pause">Ngắt 200ms</button>
          <button class="btn-mini ${mode === 'voice' ? 'active' : ''}" data-mode="voice">Tự khớp giọng</button>
          <button class="btn-mini ${mode === 'offscript' ? 'active' : ''}" data-mode="offscript">Ngoài nhánh</button>
          <button class="btn-mini ${mode === 'fluent' ? 'active' : ''}" data-mode="fluent">Trôi chảy</button>
        </div>
      </div>

      <div class="card opponent-card" style="padding:7px 10px;">
        <div class="opponent-text" style="font-size:12px; color:var(--text-sub);">
          ${state.liveSpeaker}: ${state.liveCaption}
        </div>
        <div class="opponent-trans-text" style="font-size:11px; margin-top:4px; opacity:0.85;">
          → ${state.liveTranslation}
        </div>
      </div>

      ${bodyContent}
    `;

    els.panelBody.querySelectorAll('[data-mode]').forEach((btn) => {
      btn.onclick = () => {
        const nextMode = btn.dataset.mode;
        if (nextMode === 'pause') {
          state.spokenPrefix = 'We need to';
          state.isFollowup = false;
          triggerBranchLoading(450);
          return;
        }
        if (loadingTimer) {
          clearTimeout(loadingTimer);
          loadingTimer = null;
        }
        state.speakMode = nextMode;
        if (state.speakMode === 'voice') state.lockedId = 3;
        render();
      };
    });

    els.panelBody.querySelectorAll('[data-branch]').forEach((el) => {
      el.onclick = () => {
        state.lockedId = Number(el.dataset.branch);
        state.speakMode = 'locked';
        render();
      };
    });

    const nextPauseBtn = document.getElementById('next-pause-btn');
    if (nextPauseBtn) {
      nextPauseBtn.onclick = () => {
        const chosen = activeBranches.find((b) => b.id === (state.lockedId || 3)) || activeBranches[2];
        state.spokenPrefix = `${state.spokenPrefix} ${chosen.en}`;
        state.isFollowup = true;
        state.lockedId = null;
        triggerBranchLoading(450);
      };
    }
  }

  function render() {
    els.networkBanner.classList.toggle('hidden', !state.networkLost);
    els.networkBtn.classList.toggle('active', state.networkLost);

    if (state.step === 'prep') renderPrep();
    else if (state.step === 'listen') renderListen();
    else renderSpeak();
  }

  els.tabs.querySelectorAll('.proto-tab').forEach((btn) => {
    btn.addEventListener('click', () => setStep(btn.dataset.step));
  });

  els.globalMicBtn.addEventListener('click', () => {
    setMic(!state.micOn, true);
  });

  els.networkBtn.addEventListener('click', () => {
    state.networkLost = !state.networkLost;
    render();
  });

  els.retryNetworkBtn.addEventListener('click', () => {
    state.networkLost = false;
    render();
  });

  document.addEventListener('keydown', (e) => {
    const tag = e.target?.tagName?.toLowerCase();
    if (tag === 'input' || tag === 'textarea') return;
    if (['1', '2', '3'].includes(e.key) && state.step === 'speak') {
      state.lockedId = Number(e.key);
      state.speakMode = 'locked';
      render();
    }
  });

  if (typeof chrome !== 'undefined' && chrome.runtime) {
    syncFromActiveMeet(false);
    setInterval(() => syncFromActiveMeet(true), 1200);

    chrome.runtime.onMessage.addListener((msg) => {
      if (msg?.type === 'MEET_STATUS') {
        const prevInMeet = state.inMeet;
        const prevCC = state.ccEnabled;
        state.liveMeetDetected = Boolean(msg.inMeet);
        state.inMeet = Boolean(msg.inMeet);
        state.ccEnabled = Boolean(msg.ccEnabled);

        if (prevInMeet && !state.inMeet && state.step !== 'prep') {
          endMeetingSession();
          return;
        }

        if (typeof msg.micOn === 'boolean' && msg.micOn !== state.micOn) {
          setMic(msg.micOn, true);
        }
        if (prevCC && !state.ccEnabled && state.step !== 'prep') {
          showToast('Phụ đề CC trên Google Meet vừa bị tắt', false);
        } else if (!prevCC && state.ccEnabled) {
          showToast('Đã bật Phụ đề CC trên Google Meet', true);
        }
        render();
      }

      if (msg?.type === 'MEET_CAPTION' && msg.text) {
        stopOpponentStream();
        state.liveSpeaker = msg.speaker || 'Đối phương';
        state.liveCaption = `"${msg.text}"`;
        if (state.step === 'listen' || state.step === 'speak') {
          render();
        }
      }
    });
  }

  render();
})();
