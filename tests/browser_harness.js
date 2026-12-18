/* 浏览器验收用的测试工具：在页面里执行一次，之后页面请求咪高峰时拿到的是一条"假咪高峰"音轨，
 * 里面播放指定的合成测试录音（或静音、噪音）。同时记录咪高峰请求次数、仍然开着的音轨数、送往分析接口的请求。
 * 只用于本地验收；不改页面代码，也不会把任何声音送到本练习服务器以外的地方。
 *   __h.clip = 'http://localhost:8799/Daniel-ship.wav'   下一次录音播放的文件（null = 静音）
 *   __h.noise = 0.05      改为播放这个音量的白噪音      __h.lead = 600   开口前的静音（毫秒）
 *   __h.deny = 'NotAllowedError'   拒绝权限            __h.grantDelay = 3000   过这么久才批准权限
 *   __h.offline = true    分析请求当作断网              __h.slow = 5000  分析请求延迟这么久
 */
(() => {
  const H = window.__h = { clip: null, noise: 0, lead: 600, deny: null, grantDelay: 0, offline: false, slow: 0, calls: 0, live: 0, posts: [], said: [], log: [], confirms: [] };
  const AC = window.AudioContext || window.webkitAudioContext;
  navigator.mediaDevices.getUserMedia = async () => {
    H.calls++;
    if (H.grantDelay) await new Promise(r => setTimeout(r, H.grantDelay));
    if (H.deny) { const e = new Error('test'); e.name = H.deny; throw e; }
    const ctx = new AC(); await ctx.resume();
    const dest = ctx.createMediaStreamDestination();
    let buf = null;
    if (H.noise) { buf = ctx.createBuffer(1, ctx.sampleRate * 1.5, ctx.sampleRate); const d = buf.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * H.noise; }
    else if (H.clip) buf = await ctx.decodeAudioData(await (await fetch(H.clip)).arrayBuffer());
    if (buf) { const s = ctx.createBufferSource(); s.buffer = buf; s.connect(dest); s.start(ctx.currentTime + H.lead / 1000); }
    H.live++; H.cur = { ctx, dest };
    dest.stream.getTracks().forEach(t => { const stop = t.stop.bind(t); let done = false; t.stop = () => { if (!done) { done = true; H.live--; ctx.close(); } stop(); }; });
    return dest.stream;
  };
  const f = window.fetch;
  window.fetch = async (u, o) => {
    if (/api\/(coach\/turn|assess\/item)/.test(String(u))) {
      H.posts.push(String(u).replace(/sid=[a-f0-9]+&?/, '').replace(/uid=[a-f0-9]+&?/, ''));
      if (H.offline) throw new TypeError('offline (test)');
      if (H.slow) await new Promise(r => setTimeout(r, H.slow));
    }
    return f(u, o);
  };
  // 记录合成语音说过的话，用来检查"咪高峰就绪之前没有叫用户读"
  const sp = speechSynthesis.speak.bind(speechSynthesis);
  speechSynthesis.speak = u => { if (u.text.trim()) H.said.push(u.text); return sp(u); };
  // 记录底部状态栏的每一次变化（阶段 | 状态文字 | 主按钮 | 仍开着的音轨数）
  let last = '';
  setInterval(() => {
    const st = document.getElementById('status'), mb = document.getElementById('mainBtn'); if (!st || !mb || typeof R === 'undefined') return;
    const k = R.phase + '|' + st.textContent + '|' + mb.textContent;
    if (k !== last) { last = k; H.log.push(Math.round(performance.now()) + ' ' + k + ' live=' + H.live); }
  }, 50);
  // 确认框自动按"确定"，并记下问了什么
  window.confirm = t => { H.confirms.push(t); return H.answer !== false; };
  H.sleep = ms => new Promise(r => setTimeout(r, ms));
  H.until = async (f, n = 300) => { for (let i = 0; i < n && !f(); i++) await H.sleep(100); return f(); };
  return 'harness ready';
})()

/* 批量回放：把一批测试录音逐条经"假咪高峰 → 页面自动断句 → 上传分析"走一遍，结果放在 __h.results。
 * 用法（先进入某个目标句的练习页）：__h.batch(['http://localhost:8799/Daniel-ship.wav', ...]) */
__h.batch = async clips => {
  const H = __h, m = document.getElementById('mainBtn'); H.results = H.results || []; H.running = true; P.voice = false;
  for (const clip of clips) {
    H.clip = clip; H.noise = 0; const n = H.posts.length, t0 = performance.now(); let tWait = 0, tRec = 0, tSend = 0;
    stopAudio(); m.click();
    await H.until(() => R.phase === 'waiting' || R.phase === 'ready'); tWait = performance.now();
    await H.until(() => R.phase === 'recording' || R.phase === 'ready', 120); tRec = performance.now();
    await H.until(() => R.phase === 'analysing' || R.phase === 'ready', 150); tSend = performance.now();
    await H.until(() => R.phase === 'feedback' || R.phase === 'failed' || R.phase === 'ready', 600);
    const r = P.reply || {}, sent = H.posts.length > n;
    H.results.push({ clip: clip.split('/').pop(), target: P.target, sent, segments: H.posts.length - n, verdict: sent ? r.verdict || r.kind : 'not sent', reason: r.reason || null,
      heard: r.heard || '', focus: r.focus ? r.focus.word + ' ' + r.focus.expected + '>' + r.focus.heard : null, unsure: !!r.unsure, second: r.second_listen ? r.second_listen.result : null,
      audio_s: r.audio_seconds, quiet: r.audio_quiet_ratio, server_s: r.server_seconds, round_ms: r.client && r.client.round_trip_ms,
      start_ms: Math.round(tWait - t0), speech_to_send_ms: Math.round(tSend - tRec) });
    await H.sleep(300);
  }
  H.running = false;
};

/* 咪高峰保持打开时（完整诊断、连续对话），往同一条音轨里再"说"一段：__h.say(url) */
__h.say = async url => {
  const { ctx, dest } = __h.cur; const buf = await ctx.decodeAudioData(await (await fetch(url)).arrayBuffer());
  const s = ctx.createBufferSource(); s.buffer = buf; s.connect(dest); s.start(ctx.currentTime + 0.4);
};

/* 版面检查：有没有横向溢出、小于 44×44 的可点元素、小于 14px 的文字，底部操作区占屏幕多高 */
__h.measure = () => {
  const vw = innerWidth, vh = innerHeight, vis = e => e.offsetParent !== null, box = e => e.getBoundingClientRect();
  const small = [...document.querySelectorAll('button, a.cell, a.btn, input')].filter(vis)
    .map(e => [e.textContent.trim().slice(0, 12) || e.id, Math.round(box(e).width), Math.round(box(e).height)]).filter(x => x[1] < 44 || x[2] < 44);
  const over = [...document.querySelectorAll('main *')].filter(vis).filter(e => box(e).right > vw + 1 || box(e).left < -1).map(e => e.tagName + '#' + e.id + '.' + e.className).slice(0, 5);
  const fonts = [...document.querySelectorAll('main *')].filter(vis).filter(e => e.children.length === 0 && e.textContent.trim()).map(e => parseFloat(getComputedStyle(e).fontSize));
  const bar = document.getElementById('micbar'), barH = bar && !bar.hidden ? box(bar).height : 0;
  return { vw, vh, pageWiderThanScreen: document.documentElement.scrollWidth > vw, tooSmall: small, overflowing: over, minFontPx: Math.min(...fonts),
           barHeight: Math.round(barH), barShareOfScreen: +(barH / vh).toFixed(2), contentWidth: Math.round(box(document.querySelector('main')).width) };
};
