/* Dashboard section uses the chat shell, theme, credentials and polling loop. */
window.SparkDashboard = {
activity(s) {
  if (!s) return 'Offline';
  if (s.loading) return 'Loading model';
  if (s.unloaded) return 'Unloaded';
  if (s.busy) {
    if (Number.isFinite(s.reading) && Number.isFinite(s.generating)) {
      if (s.reading && s.generating) return `${s.reading} reading · ${s.generating} generating`;
      if (s.reading) return s.reading === 1 ? 'Reading' : `Reading ${s.reading} prompts`;
      if (s.generating) return s.generating === 1 ? 'Generating' : `Generating ${s.generating} replies`;
    }
    return s.live_tokens ? 'Generating' : 'Reading';
  }
  return s.model ? 'Ready' : 'No model';
},
mount(root) {

const $ = id => root.querySelector('#dash-' + id);
const fmt = n => Number.isFinite(n) ? Math.round(n).toLocaleString() : '—';
const rate = n => Number.isFinite(n) && n > 0 ? n.toFixed(1) : '—';
const seconds = ms => Number.isFinite(ms) ? (ms / 1000).toFixed(2) + ' s' : '—';
const gb = n => (n / 2 ** 30).toFixed(1) + ' GiB';
const decode = r => r?.completion_tokens > 1 && r.decode_ms > 0 ? (r.completion_tokens - 1) * 1000 / r.decode_ms : 0;
const prefill = r => r?.prefill_ms > 0 ? Math.max(0, r.prompt_tokens - r.cached_tokens) * 1000 / r.prefill_ms : 0;
const experts = SparkExperts.mount($('experts'));
function tone(s) { return !s ? 'off' : s.busy || s.loading ? 'busy' : s.model && !s.unloaded ? 'ok' : 'off'; }
const when = at => Number.isFinite(at) ? new Date(at * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }) : '—';
function requests(list) {
  const body = $('requests'), empty = $('requests-empty');
  if (!body) return;
  body.replaceChildren();
  for (const r of list.slice(-8).reverse()) {
    const row = document.createElement('tr'), cells = [
      [when(r.at), 'num mut'], [r.model || '—', 'ell'],
      [`${fmt(r.prompt_tokens)} → ${fmt(r.completion_tokens)}`, 'num r'], [r.prefill_ms > 0 ? seconds(r.prefill_ms) : '—', 'num r'],
      [decode(r) > 0 ? decode(r).toFixed(1) + ' tok/s' : '—', 'num r'], [r.finish || '—', ''],
    ];
    for (const [text, cls] of cells) { const td = document.createElement('td'); td.textContent = text; td.className = cls; row.append(td); }
    body.append(row);
  }
  if (empty) empty.hidden = list.length > 0;
}
// Idle Chat polls every 2.5 s; allow network time before treating an observation as missing.
const WINDOW_MS = 60000, RATE_MS = 2000, GAP_MS = 5000;
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000, 8000, 10000, 16000, 20000, 32000, 50000];
let previous = null, latest = null, samples = [], counters = [], live = null, decodeShown = 0, sampleSecond = null, model = null;
function chart(id, values, now, shown = 0, continuous = true) {
  const svg = typeof id === 'string' ? $(id) : id, data = values.filter(p => p.at > now - WINDOW_MS && p.at <= now);
  const peak = Math.max(40, Number.isFinite(shown) ? shown : 0, ...data.map(p => Number.isFinite(p.value) ? p.value : 0));
  const max = STEPS.find(n => n >= peak * 1.15) || Math.ceil(peak * 1.15 / 10000) * 10000;
  const name = id === 'prefill-chart' ? 'Completed prompt averages' : 'Live decode throughput';
  const color = id === 'prefill-chart' ? 'var(--sky)' : 'var(--accent)';
  // The scale and empty-state labels are HTML beside the chart: text inside the stretched SVG would be distorted.
  const scale = typeof id === 'string' ? $(id.replace('chart', 'scale')) : null, empty = typeof id === 'string' ? $(id.replace('chart', 'empty')) : null;
  svg.replaceChildren();
  svg.setAttribute('aria-label', `${name} over the last 60 seconds. Scale: 0 to ${max.toLocaleString()} tokens per second.`);
  const shape = (tag, attrs, text) => {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    if (text != null) e.textContent = text;
    svg.append(e);
  };
  shape('line', { x1: 0, x2: 220, y1: 55, y2: 55, stroke: 'var(--line)', 'vector-effect': 'non-scaling-stroke' });
  let segment = [], lastAt = null, measured = false;
  const flush = () => {
    if (segment.length === 1) shape('circle', { cx: segment[0][0], cy: segment[0][1], r: 1.8, fill: color });
    else if (segment.length) {
      const points = segment.map(p => p.join(',')).join(' ');
      shape('polygon', { points: `${segment[0][0]},55 ${points} ${segment.at(-1)[0]},55`, fill: color, 'fill-opacity': .14, stroke: 'none' });
      shape('polyline', { points, fill: 'none', stroke: color, 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke', 'stroke-linejoin': 'round' });
    }
    segment = [];
  };
  for (const p of data) {
    if (!Number.isFinite(p.value) || p.value < 0) { flush(); lastAt = null; continue; }
    if (continuous && lastAt != null && p.at - lastAt > GAP_MS) flush();
    segment.push([+(220 * (1 - (now - p.at) / WINDOW_MS)).toFixed(2), +(55 - p.value / max * 45).toFixed(2)]);
    lastAt = p.at; measured = true;
  }
  flush();
  if (measured) shape('line', { x1: 0, x2: 220, y1: 10, y2: 10, stroke: 'var(--line)', 'stroke-dasharray': '3 3', 'vector-effect': 'non-scaling-stroke' });
  if (scale) { scale.textContent = measured ? `${fmt(max)} tok/s` : ''; scale.hidden = !measured; }
  if (empty) empty.hidden = measured;
}
function sample(s, now, wall) {
  const cumulative = Number.isFinite(s.output_tokens), tokens = cumulative ? s.output_tokens : s.live_tokens;
  const reset = model !== s.model || (latest && (s.uptime_s < latest.uptime || s.requests < latest.requests
    || cumulative && s.output_tokens < latest.output));
  if (reset) { samples = []; counters = []; previous = null; sampleSecond = null; live = null; model = s.model; }
  latest = { uptime: s.uptime_s, requests: s.requests, output: s.output_tokens };
  const second = Math.floor(wall / 1000);
  const ready = !!s.model && !s.loading && !s.unloaded;
  const changed = previous && (previous.ready !== ready || !!previous.busy !== !!s.busy
    || previous.requests !== s.requests || cumulative !== previous.cumulative || tokens < previous.tokens);
  if (sampleSecond === second && !changed) return;
  sampleSecond = second;
  const continuous = previous && previous.ready && ready && now >= previous.at && now - previous.at <= GAP_MS;
  const same = continuous && cumulative === previous.cumulative && tokens >= previous.tokens && now > previous.at
    && (cumulative || previous.busy && s.busy && previous.requests === s.requests);
  if (!same) {
    counters = [];
    // The preceding idle observation is a valid zero baseline for a newly started request.
    if (!cumulative && continuous && !previous.busy && s.busy && previous.requests === s.requests && now > previous.at) counters.push({ at: previous.at, tokens: 0 });
  }
  live = ready && (!s.busy || s.live_tokens === 0) ? 0 : null;
  if (ready && (cumulative || s.busy) && Number.isFinite(tokens)) {
    counters.push({ at: now, tokens });
    while (counters.length > 2 && counters[1].at <= now - RATE_MS) counters.shift();
    const first = counters[0], next = counters[1];
    if (next) {
      const start = Math.max(first.at, now - RATE_MS);
      const baseline = first.tokens + (next.tokens - first.tokens) * (start - first.at) / (next.at - first.at);
      live = (tokens - baseline) * 1000 / (now - start);
    }
  }
  // A new counter needs a second observation, but does not mean the connection was lost.
  // Keep its neighboring measurements joined; only unavailable telemetry breaks the line.
  if (live != null || !continuous) samples.push({ at: wall, value: live });
  samples = samples.filter(p => wall - p.at < WINDOW_MS);
  previous = { busy: s.busy, ready, requests: s.requests, tokens, cumulative, at: now };
}
// Hardware history is independent of inference/model state and keeps collecting in Chat and while paused.
function systemMonitor() {
  // One tile per resource: name and kind, reading, device, trace, and the range's average and peak.
  const definitions = [['CPU', 'var(--accent)', 'load'], ['GPU', 'var(--sky)', 'load'], ['RAM', 'var(--violet)', 'used'], ['VRAM', 'var(--num)', 'used'], ['SSD', 'var(--sage)', 'active']];
  let history = [], frozen = null, range = 60000, anchor = 0, hover = null, connected = false, uptime = null;
  const percent = n => Number.isFinite(n) && n >= 0 && n <= 100 ? n : null;
  const H = 56, level = value => +(H - 1 - value * (H - 2) / 100).toFixed(2);
  const shape = (parent, tag, attrs) => {
    const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attrs)) e.setAttribute(key, value);
    parent.append(e); return e;
  };
  const element = (parent, tag, className, text) => {
    const e = document.createElement(tag); if (className) e.className = className;
    if (text != null) e.textContent = text;
    parent.append(e); return e;
  };
  const rows = definitions.map(([name, color, kind], index) => {
    const row = element($('resources'), 'div', 'resource'); row.style.setProperty('--resource-color', color);
    const head = element(row, 'div', 'resource-head');
    element(head, 'span', 'resource-name', name); element(head, 'span', 'resource-kind', kind);
    const reading = element(row, 'div', 'resource-value'), number = element(reading, 'span', '', '—'), unit = element(reading, 'span', 'resource-unit');
    const device = element(row, 'div', 'resource-device');
    const wrap = element(row, 'div', 'resource-plot');
    const svg = shape(wrap, 'svg', { class: 'resource-chart', viewBox: `0 0 220 ${H}`, preserveAspectRatio: 'none', role: 'img', tabindex: 0,
      'aria-label': `${name} load, no measurements yet. Use arrow keys to inspect history.` });
    shape(svg, 'path', { d: `M0 ${H - .5}H220`, fill: 'none', stroke: 'var(--line)', 'vector-effect': 'non-scaling-stroke' });
    const trace = shape(svg, 'g', {}), cursor = shape(svg, 'g', {}), tip = element(wrap, 'span', 'resource-tip');
    tip.hidden = true;
    const stats = element(row, 'div', 'resource-stats'), avgLabel = element(stats, 'span', '', 'avg '), peakLabel = element(stats, 'span', '', 'peak ');
    const avg = element(avgLabel, 'b', '', '—'), peak = element(peakLabel, 'b', '', '—');
    svg.addEventListener('pointermove', e => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      hover = anchor - range + Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width)) * range; inspect();
    });
    const clear = () => { hover = null; inspect(); };
    svg.addEventListener('pointerleave', clear); svg.addEventListener('blur', clear);
    svg.addEventListener('keydown', e => {
      if (e.key === 'Escape') { clear(); return; }
      if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      hover = e.key === 'Home' ? anchor - range : e.key === 'End' ? anchor
        : Math.max(anchor - range, Math.min(anchor, (hover ?? anchor) + (e.key === 'ArrowLeft' ? -1000 : 1000)));
      inspect(); svg.setAttribute('aria-label', `${name}: ${tip.textContent}. Use arrow keys to inspect history.`);
    });
    return { name, color, row, number, unit, svg, trace, cursor, tip, device, avg, peak, index };
  });
  // Device names lose vendor marks and core counts so the tile line fits; the tile's title keeps the full name.
  const cpuName = n => n.replace(/\((R|TM)\)/gi, '').replace(/\s+CPU\s+@.*$/i, '').replace(/\s+\d+-Core Processor$/i, '').replace(/\s+/g, ' ').trim();
  const gpuName = n => n.replace(/^NVIDIA\s+(GeForce\s+)?/i, '').replace(/^AMD\s+(Radeon\s+)?/i, 'Radeon ').trim();
  function readings(s) {
    const y = s?.system || {};
    const unknown = name => ({ value: null, text: '—', unit: '', title: `${name} telemetry unavailable`, key: name });
    const load = (name, value, title, key = name, device = '') => percent(value) == null ? unknown(name)
      : { value, text: Math.round(value).toString(), unit: '%', title, key, device };
    const memory = (name, used, total, extra = '', device = '') => !Number.isFinite(used) || used < 0 || !Number.isFinite(total) || total <= 0 || used > total ? unknown(name)
      : { value: 100 * used / total, text: (used / 2 ** 30).toFixed(1), unit: ` / ${(total / 2 ** 30).toFixed(1)} GiB`,
        title: `${name}: ${gb(used)} / ${gb(total)} (${(100 * used / total).toFixed(1)}% used)${extra}`, key: `${name}:${total}`,
        device: device || `${name === 'RAM' ? 'System' : 'Graphics'} memory` };
    const gpus = (Array.isArray(y.gpus) ? y.gpus : []).filter(g => g && percent(g.utilization) != null);
    // Prefer the active device when its name identifies it uniquely; otherwise explicitly report the busiest monitored GPU.
    const matches = gpus.filter(g => g.name === s?.device);
    const gpu = matches.length === 1 ? matches[0] : gpus.reduce((best, g) => !best || g.utilization > best.utilization ? g : best, null);
    const rss = Number.isFinite(y.rss) && y.rss >= 0 ? y.rss : null;
    return [load('CPU', y.cpu_pct, `${y.cpu || 'System CPU'}${y.threads ? ` · ${y.threads} threads` : ''}`, 'CPU',
        `${y.cpu ? cpuName(y.cpu) : 'System CPU'}${y.threads ? ` · ${y.threads} threads` : ''}`),
      load('GPU', gpu?.utilization, `${matches.length === 1 ? 'Active' : 'Busiest monitored'} GPU: ${gpu?.name || 'unavailable'} · system-wide use`, `GPU:${gpu?.id}`,
        `${matches.length === 1 ? '' : 'Busiest · '}${gpu?.name ? gpuName(gpu.name) : 'GPU'}`),
      memory('RAM', y.ram_used, y.ram_total, rss != null ? ` · Spark ${gb(rss)} included in system use` : '', rss != null ? `Spark ${gb(rss)}` : ''),
      // With no model loaded (or after Unload) the model's own reading is gone; the driver's device-wide one stands in.
      memory('VRAM', ...(s?.vram || [gpu?.memory_used, gpu?.memory_total]), ' · all processes on the device', 'All processes on the device'),
      load('SSD', y.ssd_pct, `SSD active time: ${y.ssd_device || 'unavailable'} · busiest monitored SSD`, `SSD:${y.ssd_device}`, `Busiest · ${y.ssd_device || 'SSD'}`)];
  }
  function inspect() {
    const data = frozen?.history || history;
    const nearest = hover == null ? null : data.reduce((best, p) => p.at < anchor - range || p.at > anchor ? best
      : !best || Math.abs(p.at - hover) < Math.abs(best.at - hover) ? p : best, null);
    rows.forEach(r => {
      r.cursor.replaceChildren(); r.tip.hidden = hover == null;
      if (hover == null) return;
      const point = nearest && Math.abs(nearest.at - hover) <= GAP_MS / 2 ? nearest : null, reading = point?.values[r.index];
      const x = 220 * (1 - (anchor - (point?.at ?? hover)) / range);
      shape(r.cursor, 'line', { x1: x, x2: x, y1: 0, y2: H, stroke: 'var(--muted)', 'stroke-dasharray': '2 2', 'vector-effect': 'non-scaling-stroke' });
      if (reading?.value != null) shape(r.cursor, 'circle', { cx: x, cy: level(reading.value), r: 2, fill: r.color });
      r.tip.textContent = point ? `${new Date(point.at).toLocaleTimeString()} · ${reading.value == null ? 'Unavailable' : reading.value.toFixed(1) + '%'}` : 'No sample';
      r.tip.style.left = '0';
    });
  }
  function draw() {
    anchor = frozen?.at ?? Date.now();
    const data = (frozen?.history || history).filter(p => p.at > anchor - range && p.at <= anchor);
    const current = frozen || anchor - (data.at(-1)?.at ?? 0) <= GAP_MS ? data.at(-1) : null;
    rows.forEach(r => {
      const reading = current?.values[r.index], valid = reading?.value != null;
      r.number.textContent = valid ? reading.text : '—'; r.unit.textContent = valid ? reading.unit : '';
      r.row.className = valid ? 'resource' : 'resource empty';
      r.row.title = reading?.title || `${r.name} telemetry unavailable`;
      r.device.textContent = valid ? reading.device : 'Telemetry unavailable';
      r.trace.replaceChildren(); let segment = [], previous = null, sum = 0, count = 0, top = null;
      const flush = () => {
        if (segment.length === 1) shape(r.trace, 'circle', { cx: segment[0][0], cy: segment[0][1], r: 1.8, fill: r.color });
        else if (segment.length) {
          const points = segment.map(p => p.join(',')).join(' ');
          shape(r.trace, 'polygon', { points: `${segment[0][0]},${H} ${points} ${segment.at(-1)[0]},${H}`, fill: r.color, 'fill-opacity': .14, stroke: 'none' });
          shape(r.trace, 'polyline', { points, fill: 'none', stroke: r.color, 'stroke-width': 1.75, 'vector-effect': 'non-scaling-stroke', 'stroke-linejoin': 'round' });
        }
        segment = [];
      };
      for (const point of data) {
        const value = point.values[r.index];
        if (value.value == null) { flush(); previous = null; continue; }
        if (previous && (point.at - previous.at > GAP_MS || value.key !== previous.key)) flush();
        segment.push([+(220 * (1 - (anchor - point.at) / range)).toFixed(2), level(value.value)]);
        previous = { at: point.at, key: value.key };
        sum += value.value; count++; top = Math.max(top ?? 0, value.value);
      }
      flush();
      // Range statistics are percentages for every resource: load, active time, or share of memory used.
      r.avg.textContent = count ? Math.round(sum / count) + '%' : '—';
      r.peak.textContent = count ? Math.round(top) + '%' : '—';
      r.svg.setAttribute('aria-label', `${r.name} load over the last ${range / 1000} seconds. Scale: 0 to 100 percent. ${valid ? reading.title : 'Telemetry unavailable'}. Use arrow keys to inspect history.`);
    });
    $('system-state').textContent = frozen ? connected ? 'Paused' : 'Paused · offline' : connected ? current ? 'Live' : 'Waiting' : 'Offline';
    $('system-state').setAttribute('data-state', frozen ? 'paused' : connected && current ? 'live' : 'offline');
    $('system-range').textContent = range === 60000 ? 'Last minute' : 'Last 5 minutes';
    inspect();
  }
  for (const seconds of [60, 300]) $('system-' + seconds).addEventListener('click', () => {
    range = seconds * 1000; hover = null;
    for (const n of [60, 300]) $('system-' + n).setAttribute('aria-pressed', String(n === seconds));
    draw();
  });
  // The button keeps one name and reports paused through aria-pressed; the icon and tooltip show the next action.
  $('system-pause').addEventListener('click', () => {
    frozen = frozen ? null : { at: Date.now(), history: history.slice() }; hover = null;
    const button = $('system-pause');
    button.setAttribute('aria-pressed', String(!!frozen)); button.title = frozen ? 'Resume' : 'Pause';
    button.querySelector('path')?.setAttribute('d', frozen ? 'M8 5v14l11-7z' : 'M9 5v14M15 5v14');
    draw();
  });
  draw();
  return { update(s, visible, observed) {
    if (!observed) { if (visible) draw(); return; }
    const now = Date.now();
    if (s && Number.isFinite(s.uptime_s)) {
      if (uptime != null && s.uptime_s < uptime) history = [];
      uptime = s.uptime_s;
    }
    connected = !!s;
    const point = { at: now, values: readings(s), connected }, last = history.at(-1);
    if (last && Math.floor(last.at / 1000) === Math.floor(now / 1000) && connected === last.connected) history[history.length - 1] = point;
    else history.push(point);
    history = history.filter(p => now - p.at <= 300000).slice(-1200);
    if (visible) draw();
  } };
}
const system = systemMonitor();
function update(s, visible = true, observed = true) {
  system.update(s, visible, observed);
  if (!s) {
    if (previous) samples.push({ at: Date.now(), value: null });
    previous = null; counters = []; live = null; sampleSecond = null;
    if (!visible) return;
    experts.update(null);
    $('state').textContent = 'Offline'; $('state').className = 'chip bad';
    $('refresh').textContent = 'Connection lost · timing and memory values are from the last successful update';
    return;
  }
  const now = performance.now(), wall = Date.now();
  sample(s, now, wall);
  const history = s.recent || [], last = history.findLast(r => !r.model || r.model === s.model);
  const outputActive = s.busy || live > 0;
  decodeShown = outputActive ? live : decode(last);
  if (!visible) return;
  $('refresh').textContent = 'Last 60 s · live decode · completed prompt averages';
  $('model').textContent = s.model || 'No model loaded · choose a model in Chat';
  $('state').textContent = SparkDashboard.activity(s);
  $('state').className = 'chip ' + ({ ok: 'ok', busy: 'warn', off: '' })[tone(s)];
  requests(history);
  $('device').textContent = [s.backend?.toUpperCase(), s.device || s.system?.cpu].filter(Boolean).join(' · ') || 'Server connected';
  $('decode-label').textContent = outputActive ? 'Live output' : 'Last decode';
  $('decode').textContent = rate(decodeShown);
  $('prefill').textContent = rate(prefill(last));
  $('decode-note').textContent = s.busy ? `${fmt(s.live_tokens)} tokens · ${fmt(s.busy)} active request${s.busy === 1 ? '' : 's'} · all clients` : live > 0 ? 'Output across all clients · last 2 s' : last ? `${fmt(last.completion_tokens)} tokens in ${seconds(last.decode_ms)}` : 'No completed replies yet';
  $('prefill-note').textContent = last ? `${fmt(last.prompt_tokens - last.cached_tokens)} new · ${fmt(last.cached_tokens)} reused` : 'No prompt processed yet';
  chart('decode-chart', samples, wall, decodeShown);
  const prompts = history.filter(r => (!r.model || r.model === s.model) && prefill(r) > 0)
    .map(r => ({ at: r.at * 1000 + r.prefill_ms, value: prefill(r) })).sort((a, b) => a.at - b.at);
  chart('prefill-chart', prompts, wall, prefill(last), false);
  $('facts').replaceChildren();
  for (const [label, value] of [['First token', last ? seconds(last.prefill_ms) : '—'], ['Context capacity', s.ctx ? fmt(s.ctx) + ' tokens' : '—'], ['Replies since start', fmt(s.requests)], ['Tokens generated', fmt(s.completion_tokens)], ['Expert cache hits', s.experts && s.experts[0] + s.experts[1] ? (100 * s.experts[0] / (s.experts[0] + s.experts[1])).toFixed(1) + '%' : '—'], ['Uptime', fmt(s.uptime_s / 60) + ' min']]) {
    const dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = label; dd.textContent = value; $('facts').append(dt, dd);
  }
  experts.update(s);
}
experts.update(null); chart('decode-chart', [], Date.now()); chart('prefill-chart', [], Date.now());
return { update, get rate() { return live; }, drawDecode(svg) { chart(svg, samples, Date.now(), decodeShown); } };
} };
