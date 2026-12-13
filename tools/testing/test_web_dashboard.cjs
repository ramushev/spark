// Dependency-free DOM contract checks; run with node --test tools/testing/test_web_dashboard.cjs.
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const web = path.join(__dirname, '../../src/web');

function browserStore(initial = {}, { readonly = false, blocked = false } = {}) {
  const values = new Map(Object.entries(initial));
  const localStorage = {
    get length() { if (blocked) throw Error('Storage blocked'); return values.size; },
    key(i) { return [...values.keys()][i] ?? null; },
    getItem(key) { if (blocked) throw Error('Storage blocked'); return values.get(key) ?? null; },
    setItem(key, value) { if (blocked || readonly) throw Error('Storage unavailable'); values.set(key, value); },
  };
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const source = html.slice(html.indexOf('function previousStoragePrefix()'), html.indexOf('const esc ='));
  const sandbox = { localStorage };
  vm.createContext(sandbox); vm.runInContext(source + '\nglobalThis.browserStore = store;', sandbox);
  return { store: sandbox.browserStore, values };
}

test('browser settings copy a recognized previous chat namespace into Spark keys', () => {
  const chats = JSON.stringify([{ id: 'c1', title: 'Example', msgs: [{ role: 'user', content: 'Hello' }] }]);
  const { store, values } = browserStore({ 'previous.chats': chats, 'previous.cur': 'c1', 'previous.temp': '0.5' });
  assert.equal(store.get('chats', '[]'), chats);
  assert.equal(store.get('cur', ''), 'c1');
  assert.equal(store.get('temp', '0.7'), '0.5');
  assert.equal(values.get('spark.chats'), chats);
  assert.equal(values.get('previous.chats'), chats, 'the original data stays recoverable');
  assert.equal(store.set('temp', '0.8'), true);
  assert.equal(values.get('spark.temp'), '0.8');
  assert.equal(values.get('previous.temp'), '0.5');
});

test('existing Spark values take precedence over previous browser settings', () => {
  const chats = JSON.stringify([{ id: 'c1', title: 'Example', msgs: [] }]);
  const { store } = browserStore({ 'previous.chats': chats, 'previous.cur': '', 'previous.temp': '0.5', 'spark.temp': '0.9', 'spark.chats': '[]' });
  assert.equal(store.get('temp', '0.7'), '0.9');
  assert.equal(store.get('chats', '[]'), '[]');
});

test('browser migration ignores unrelated, invalid and ambiguous namespaces', () => {
  const chats = JSON.stringify([{ id: 'c1', title: 'Example', msgs: [] }]);
  for (const initial of [
    { 'other.chats': chats },
    { 'other.chats': '[]', 'other.cur': '' },
    { 'other.chats': 'invalid', 'other.cur': '' },
    { 'other.chats': '[{"id":"c1"}]', 'other.cur': 'c1' },
    { 'other.chats': chats, 'other.cur': 'missing' },
    { 'first.chats': chats, 'first.cur': 'c1', 'second.chats': chats, 'second.cur': 'c1' },
  ]) {
    const { store, values } = browserStore(initial);
    assert.equal(store.previous, null);
    assert.equal(store.get('chats', '[]'), '[]');
    assert.equal(values.has('spark.chats'), false);
  }
});

test('browser storage failures preserve readable data and allow safe defaults', () => {
  const chats = JSON.stringify([{ id: 'c1', title: 'Example', msgs: [] }]);
  const { store } = browserStore({ 'previous.chats': chats, 'previous.cur': 'c1' }, { readonly: true });
  assert.equal(store.get('chats', '[]'), chats);
  assert.equal(store.set('chats', '[]'), false);
  const blocked = browserStore({}, { blocked: true }).store;
  assert.equal(blocked.get('chats', '[]'), '[]');
  assert.equal(blocked.set('chats', '[]'), false);
});

function thinkingEnv(initial = {}) {
  const values = new Map(Object.entries(initial));
  const control = () => ({
    value: '', sync() {}, focus() {}, replaceChildren(...options) {
      this.options = options;
      this.value = options[0]?.value ?? '';
    },
  });
  const effort = control(), defaultEffort = control();
  effort.replaceChildren(...['off', 'low', 'high', 'xhigh'].map(value => ({ value, textContent: value })));
  const nodes = new Map([['effort', effort], ['default-effort', defaultEffort]]);
  const $ = id => {
    if (!nodes.has(id)) nodes.set(id, control());
    return nodes.get(id);
  };
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const source = html.slice(html.indexOf('const THINKING_EFFORTS ='), html.indexOf("$('base').value"));
  const sandbox = {
    store: { get: (key, fallback) => values.get(key) ?? fallback, set: (key, value) => values.set(key, value) },
    $, opt: (value, textContent) => ({ value: String(value), textContent }),
    setv: (id, value) => { $(id).value = value; }, drop() {},
  };
  vm.createContext(sandbox); vm.runInContext(source, sandbox);
  return { sandbox, values, effort, defaultEffort, html, $ };
}

test('thinking effort preserves old on/off preferences and prefers a valid saved level', () => {
  for (const [initial, expected] of [
    [{}, 'off'], [{ think: '0' }, 'off'], [{ think: '1' }, 'high'],
    [{ think: '1', reasoning_effort: 'low' }, 'low'],
    [{ think: '0', reasoning_effort: 'xhigh' }, 'xhigh'],
    [{ think: '1', reasoning_effort: 'off' }, 'off'],
    [{ think: '1', reasoning_effort: 'invalid' }, 'high'],
  ]) {
    const { effort, defaultEffort } = thinkingEnv(initial);
    assert.equal(effort.value, expected);
    assert.equal(defaultEffort.value, expected);
  }
});

test('thinking effort changes survive a page reload', () => {
  const { effort, defaultEffort, values } = thinkingEnv({ think: '0' });
  for (const level of ['low', 'high', 'xhigh', 'off']) {
    effort.value = level; effort.onchange();
    assert.equal(values.get('reasoning_effort'), level);
    assert.equal(defaultEffort.value, level);
    assert.equal(thinkingEnv(Object.fromEntries(values)).effort.value, level);
  }
});

test('chat presets store thinking effort and preserve it when an older preset omits it', () => {
  const { sandbox, values, effort, defaultEffort, html, $ } = thinkingEnv({
    reasoning_effort: 'high', presets: JSON.stringify([{ name: 'Older preset', system: 'Be concise' }]),
  });
  vm.runInContext(html.slice(html.indexOf('const PF ='), html.indexOf('let nextSystem =')), sandbox);
  $('preset').value = '0';
  $('papply').onclick();
  assert.equal($('system').value, 'Be concise');
  assert.equal(effort.value, 'high');

  defaultEffort.value = 'xhigh'; defaultEffort.onchange();
  assert.equal(effort.value, 'xhigh');
  $('pname').value = 'Deep review';
  $('psave').onclick();
  assert.equal(JSON.parse(values.get('presets'))[1].reasoning_effort, 'xhigh');
  effort.value = 'off'; effort.onchange();
  $('papply').onclick();
  assert.equal(effort.value, 'xhigh');
  assert.equal(defaultEffort.value, 'xhigh');
});

test('chat requests send the selected effort with a consistent thinking switch and tools', () => {
  const { sandbox, effort, html } = thinkingEnv();
  const reply = html.slice(html.indexOf('async function reply('));
  const request = reply.match(/body: JSON\.stringify\((\{[\s\S]*?\n    })\)/)[1];
  Object.assign(sandbox, {
    sys: 'Be concise.', history: [{ role: 'user', content: 'Hello' }],
    sampling: { temperature: 0.7, max_tokens: 4096 }, opts: {},
    ts: { defs: [{ type: 'function', function: { name: 'test_tool' } }] },
  });
  for (const level of ['off', 'low', 'high', 'xhigh']) {
    effort.value = level;
    const payload = JSON.parse(vm.runInContext('JSON.stringify(' + request + ')', sandbox));
    assert.equal(payload.reasoning_effort, level === 'off' ? 'none' : level);
    assert.equal(payload.chat_template_kwargs.enable_thinking, level !== 'off');
    assert.equal(payload.messages[0].content, 'Be concise.');
    assert.equal(payload.messages[1].content, 'Hello');
    assert.equal(payload.max_tokens, 4096);
    assert.equal(payload.tools[0].function.name, 'test_tool');
    assert.equal(payload.stream, true);
  }
});

class Element {
  constructor(tag) { this.tagName = tag; this.children = []; this.className = ''; this.attrs = {}; this.style = { setProperty(key, value) { this[key] = String(value); } }; this.clientWidth = 736; this.hidden = false; this.events = {}; this._text = ''; }
  set textContent(text) { this._text = String(text); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  append(...children) { this.children.push(...children); }
  replaceChildren(...children) { this._text = ''; this.children = children; }
  setAttribute(key, value) { this.attrs[key] = String(value); }
  getAttribute(key) { return this.attrs[key]; }
  get classList() { return { add: cls => { this.className += ' ' + cls; } }; }
  addEventListener(type, callback) { this.events[type] = callback; }
  querySelector(selector) { return descendants(this).find(e => e.attrs.id === selector.slice(1)); }
  getContext(type) {
    assert.equal(type, '2d');
    if (!this.ctx) this.ctx = {
      fills: [], clears: [], strokes: [], fillStyle: '', strokeStyle: '', lineWidth: 1,
      fillRect(x, y, w, h) { this.fills.push({ x, y, w, h, color: this.fillStyle }); },
      clearRect(...rect) { this.clears.push(rect); },
      strokeRect(...rect) { this.strokes.push(rect); },
    };
    return this.ctx;
  }
}
function descendants(root) { return root.children.flatMap(e => [e, ...descendants(e)]); }
function env() {
  const document = { createElement: tag => new Element(tag), createElementNS: (_, tag) => new Element(tag), createTextNode: text => { const e = new Element('#text'); e.textContent = text; return e; } };
  const observers = [], frames = new Map();
  let frameId = 0;
  let time = 1000;
  class TestDate extends Date { static now() { return 1700000000000 + time; } }
  const sandbox = { document, devicePixelRatio: 1,
    getComputedStyle: () => ({ getPropertyValue: key => ({ '--expert-off': '#394b51', '--expert-cache': '#2f6b45', '--expert-ram': '#8276a8', '--expert-active': '#f5ca63', '--ink': '#dfeeec' })[key] || '' }),
    requestAnimationFrame(callback) { frames.set(++frameId, callback); return frameId; },
    cancelAnimationFrame(id) { frames.delete(id); },
    flushFrames() { const batch = [...frames.values()]; frames.clear(); batch.forEach(callback => callback()); },
    pendingFrames: () => frames.size, Date: TestDate, advanceTime: ms => { time += ms; }, performance: { now: () => time }, ResizeObserver: class {
    constructor(callback) { this.callback = callback; observers.push(this); }
    observe(target) { this.target = target; }
  } };
  sandbox.resizeExperts = width => observers.forEach(o => { o.target.clientWidth = width; o.callback(); });
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  for (const file of ['expert-map.js', 'dashboard.js']) vm.runInContext(fs.readFileSync(path.join(web, file), 'utf8'), sandbox);
  return sandbox;
}
function fixture({ name = 'MoE', n = 4, layers = 2 } = {}) {
  const rows = Array.from({ length: layers }, (_, layer) => ({ layer, draft: false, resident: '1'.repeat(n - 1) + '0', active: '0'.repeat(n - 1) + '1' }));
  return { model: name, busy: 1, loading: false, unloaded: false, expert_total: n * layers,
    expert_map: { total: n * layers, cached: (n - 1) * layers, active: layers, top_k: 2, active_ms: 1500, layers: rows } };
}
const canvases = root => descendants(root).filter(e => e.tagName === 'canvas');
const fills = root => canvases(root).flatMap(c => c.ctx.fills);
const inspection = root => descendants(root).find(e => e.className === 'expert-inspection');
const key = (canvas, name) => canvas.events.keydown({ key: name, preventDefault() {} });
const groupedRows = rects => {
  const rows = new Map();
  for (const r of rects) { if (!rows.has(r.y)) rows.set(r.y, []); rows.get(r.y).push(r); }
  return [...rows.values()];
};
function dashboardEnv() {
  const sandbox = env(), root = new Element('section');
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  for (const [, id] of html.matchAll(/id="(dash-[^"]+)"/g)) { const e = new Element('div'); e.setAttribute('id', id); root.append(e); }
  const dashboard = sandbox.SparkDashboard.mount(root);
  const s = { ...fixture(), requests: 0, completion_tokens: 0, live_tokens: 0, uptime_s: 100, recent: [], system: {} };
  const chart = id => root.querySelector('#dash-' + id + '-chart');
  const points = id => chart(id).children.filter(e => e.tagName === 'polyline').flatMap(e => e.attrs.points.split(' ').map(p => p.split(',').map(Number)));
  return { sandbox, root, dashboard, s, chart, points };
}

test('each layer reuses one canvas; unchanged snapshots draw nothing and routing restores residency', () => {
  const sandbox = env(), { SparkExperts } = sandbox, root = new Element('div');
  const view = SparkExperts.mount(root), s = fixture();
  view.update(s); sandbox.flushFrames();
  const layers = canvases(root), first = layers[0];
  assert.equal(layers.length, 2);
  assert.equal(fills(root).length, 8);
  assert.deepEqual(first.ctx.fills.map(r => r.color), ['#2f6b45', '#2f6b45', '#2f6b45', '#f5ca63']);
  assert.match(first.attrs['aria-label'], /4 experts, 3 cached in VRAM, 0 confirmed in RAM outside VRAM, 1 recently routed/);
  layers.forEach(c => { c.ctx.fills.length = 0; c.ctx.clears.length = 0; });
  view.update(s); sandbox.flushFrames();
  assert.equal(fills(root).length, 0, 'identical bit strings need no canvas operations');
  s.expert_map.layers[0].active = '1000';
  view.update(s); sandbox.flushFrames();
  assert.deepEqual(canvases(root), layers, 'polling reuses each layer canvas');
  assert.deepEqual(first.ctx.fills.map(r => r.color), ['#f5ca63', '#394b51']);
  assert.equal(first.ctx.clears.length, 0, 'a state change does not clear the layer');
  assert.equal(layers[1].ctx.fills.length, 0, 'other layers are untouched');
  assert.equal(descendants(root).some(e => e.className === 'expert-cell'), false);
  assert.equal(descendants(root).some(e => e.tagName === 'select'), false);
  assert.equal(Object.keys(first.events).some(k => k.startsWith('pointer') || k.startsWith('mouse')), false, 'no hover handlers');
  assert.equal(first.title, undefined, 'no per-expert tooltip strings');
});

test('large maps draw every expert in bounded canvases at narrow widths and high DPI', () => {
  const sandbox = env(), root = new Element('div'), view = sandbox.SparkExperts.mount(root);
  sandbox.resizeExperts(0);
  view.update(fixture({ n: 512, layers: 48 })); sandbox.flushFrames();
  const original = canvases(root);
  assert.equal(original.length, 48, '24,576 experts need only 48 canvases');
  assert.equal(fills(root).length, 0, 'a hidden component waits for its real width');
  assert.ok(descendants(root).length < 250, 'DOM size scales with layers, not expert count');
  for (const [width, dpr] of [[320, 1], [736, 1], [200, 1], [1024, 1], [512, 2], [512, 1.25], [2608, 1]]) {
    original.forEach(c => { c.ctx.fills.length = 0; });
    sandbox.devicePixelRatio = dpr; sandbox.resizeExperts(width); sandbox.flushFrames();
    assert.deepEqual(canvases(root), original);
    assert.equal(fills(root).length, 24576, 'resize redraws all real experts exactly once');
    for (const canvas of original) {
      assert.equal(canvas.width, Math.round((width - 48) * dpr));
      assert.equal(canvas.ctx.fills.length, 512);
      assert.equal(parseFloat(canvas.style.height), canvas.height / dpr);
      for (const r of canvas.ctx.fills) {
        assert.ok([r.x, r.y, r.w, r.h].every(Number.isInteger), 'marks align to bitmap pixels');
        assert.ok(r.w > 0 && r.h > 0 && r.x >= 0 && r.y >= 0);
        assert.ok(r.x + r.w <= canvas.width && r.y + r.h <= canvas.height, 'no clipping');
      }
      const rows = groupedRows(canvas.ctx.fills), sizes = rows.map(r => r.length);
      assert.ok(Math.max(...sizes) - Math.min(...sizes) <= 1, 'balanced row lengths');
      for (const row of rows) {
        assert.equal(row[0].x, 0);
        assert.equal(row.at(-1).x + row.at(-1).w, canvas.width, 'each row fills the layer');
        for (let i = 1; i < row.length; i++) assert.equal(row[i].x - row[i - 1].x - row[i - 1].w, Math.round(dpr));
      }
      assert.ok(sizes.length === 1 || Math.ceil(512 / (sizes.length - 1)) * 5 - 1 > width - 48, 'fewest rows at the 4px minimum');
    }
  }
  sandbox.resizeExperts(0); original.forEach(c => { c.ctx.fills.length = 0; });
  view.update(fixture({ n: 512, layers: 48 })); sandbox.flushFrames();
  assert.equal(fills(root).length, 0);
  sandbox.resizeExperts(736); sandbox.flushFrames();
  assert.equal(fills(root).length, 24576, 'showing the dashboard restores the map');
});

test('balanced geometry preserves expert order and keyboard navigation across uneven rows', () => {
  const sandbox = env(), root = new Element('div'), view = sandbox.SparkExperts.mount(root);
  view.update(fixture({ n: 131, layers: 1 })); sandbox.resizeExperts(320); sandbox.flushFrames();
  const canvas = canvases(root)[0];
  const rows = groupedRows(canvas.ctx.fills);
  assert.deepEqual(rows.map(r => r.length), [44, 44, 43]);
  assert.match(root.textContent, /Expert IDs 0–130 · 3 rows per layer/);
  assert.equal(canvas.attrs.tabindex, '0');
  canvas.events.focus(); sandbox.flushFrames();
  assert.match(inspection(root).textContent, /Layer 0 · Expert 0/);
  key(canvas, 'ArrowDown'); assert.match(inspection(root).textContent, /Expert 44 ·/);
  key(canvas, 'ArrowDown'); assert.match(inspection(root).textContent, /Expert 88 ·/);
  key(canvas, 'End'); assert.match(inspection(root).textContent, /Expert 130 ·/);
  key(canvas, 'ArrowRight'); assert.match(inspection(root).textContent, /Expert 130 ·/);
  key(canvas, 'ArrowUp'); assert.match(inspection(root).textContent, /Expert 86 ·/);
  key(canvas, 'Home'); assert.match(inspection(root).textContent, /Expert 0 ·/);
  key(canvas, 'ArrowLeft'); assert.match(inspection(root).textContent, /Expert 0 ·/);
  sandbox.flushFrames(); assert.ok(canvas.ctx.strokes.length > 0, 'keyboard selection is visibly outlined');
  key(canvas, 'Escape'); sandbox.flushFrames(); assert.equal(inspection(root).hidden, true);
  canvas.events.blur(); assert.equal(inspection(root).hidden, true);
});

test('mixed-size and draft layers keep labels and independently inspect VRAM, RAM and routing', () => {
  const sandbox = env(), root = new Element('div'), view = sandbox.SparkExperts.mount(root), s = fixture();
  s.expert_map = { ...s.expert_map, total: 10, cached: 6, active: 2, layers: [
    { layer: 0, draft: false, resident: '0000', active: '1000' },
    { layer: 0, draft: true, resident: '111111', active: '010000' },
  ] };
  view.update(s); sandbox.flushFrames();
  const [main, draft] = canvases(root);
  assert.equal(main.ctx.fills.length, 4); assert.equal(draft.ctx.fills.length, 6);
  assert.deepEqual(descendants(root).filter(e => e.className === 'expert-layer-id').map(e => e.textContent), ['00', 'D·00']);
  assert.match(root.textContent, /2 layers · 10 experts/);
  main.events.focus();
  assert.match(inspection(root).textContent, /^Layer 0 · Expert 0 · Outside the VRAM cache · RAM residency unconfirmed · Recently routed/);
  main.events.blur(); draft.events.focus(); key(draft, 'ArrowRight');
  assert.match(inspection(root).textContent, /^Draft · Layer 0 · Expert 1 · Cached in VRAM · RAM residency unconfirmed · Recently routed/);
});

test('VRAM, RAM and routing remain independent with live tier changes and explicit unknowns', () => {
  const sandbox = env(), root = new Element('div'), view = sandbox.SparkExperts.mount(root), s = fixture({ n: 6, layers: 1 });
  s.expert_map = { ...s.expert_map, cached: 2, cached_ram: 2, ram_unknown: 1, active: 2, ram_method: 'working_set',
    layers: [{ layer: 0, draft: false, resident: '110000', ram: '10110?', active: '010100' }] };
  view.update(s); sandbox.flushFrames();
  const canvas = canvases(root)[0], counts = descendants(root).find(e => e.className === 'expert-counts');
  assert.deepEqual(canvas.ctx.fills.map(r => r.color), ['#2f6b45', '#f5ca63', '#8276a8', '#f5ca63', '#394b51', '#394b51']);
  assert.deepEqual(counts.children.map(c => c.children[0].textContent), ['6', '2', '2', '2']);
  canvas.events.focus();
  assert.match(inspection(root).textContent, /Cached in VRAM · Cached in RAM/);
  key(canvas, 'ArrowRight'); assert.match(inspection(root).textContent, /Cached in VRAM · Not fully resident in RAM · Recently routed/);
  key(canvas, 'End'); assert.match(inspection(root).textContent, /RAM residency unconfirmed/);
  canvas.events.blur(); sandbox.flushFrames(); canvas.ctx.fills.length = 0;
  s.expert_map.layers[0] = { layer: 0, draft: false, resident: '001000', ram: '11010?', active: '000000' };
  s.expert_map.cached = 1; s.expert_map.cached_ram = 3; s.expert_map.active = 0;
  view.update(s); sandbox.flushFrames();
  assert.equal(canvases(root)[0], canvas);
  assert.deepEqual(canvas.ctx.fills.map(r => r.color), ['#8276a8', '#8276a8', '#2f6b45', '#8276a8']);
  assert.deepEqual(counts.children.map(c => c.children[0].textContent), ['6', '1', '3', '0']);
  delete s.expert_map.cached_ram; delete s.expert_map.layers[0].ram;
  view.update(s); sandbox.flushFrames();
  assert.equal(counts.children[2].children[0].textContent, '–');
  canvas.events.focus(); assert.match(inspection(root).textContent, /RAM residency unconfirmed/);
  s.expert_map.cached_ram = 0; s.expert_map.ram_unknown = 5; s.expert_map.layers[0].ram = '??????';
  view.update(s); assert.equal(counts.children[2].children[0].textContent, '–');
  view.update(null); assert.deepEqual(counts.children.map(c => c.children[0].textContent), ['–', '–', '–', '–']);
});

test('queued updates coalesce and loading, disconnects or model replacement clear old canvases', () => {
  const sandbox = env(), root = new Element('div'), view = sandbox.SparkExperts.mount(root);
  const s = fixture({ n: 512, layers: 64 });
  view.update(s); view.update(s);
  assert.equal(sandbox.pendingFrames(), 1);
  const stale = canvases(root)[0];
  view.update(null); sandbox.flushFrames();
  assert.equal(sandbox.pendingFrames(), 0); assert.equal(stale.ctx.fills.length, 0);
  assert.equal(canvases(root).length, 0); assert.match(root.textContent, /offline/);
  view.update({ model: 'Dense', expert_total: 0 }); assert.match(root.textContent, /dense model/);
  view.update({ model: 'Other backend', expert_total: 8 }); assert.match(root.textContent, /not available/);
  view.update({ ...fixture(), loading: true }); assert.match(root.textContent, /Loading model/);
  view.update(fixture({ name: 'Different model', n: 8, layers: 1 })); sandbox.flushFrames();
  assert.equal(canvases(root).length, 1); assert.equal(fills(root).length, 8);
  view.update(fixture({ name: 'Another model', n: 4, layers: 1 })); sandbox.flushFrames();
  assert.equal(canvases(root).length, 1); assert.equal(fills(root).length, 4);
});

test('dashboard uses real stats and treats model names as text', () => {
  const sandbox = env(), root = new Element('section');
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  for (const [, id] of html.matchAll(/id="(dash-[^"]+)"/g)) { const e = new Element('div'); e.setAttribute('id', id); root.append(e); }
  const dashboard = sandbox.SparkDashboard.mount(root);
  const s = { ...fixture({ name: '<img src=x onerror=alert(1)>' }), backend: 'cpu', device: '', live_tokens: 6, ctx: 4096, requests: 1, completion_tokens: 11, uptime_s: 60,
    system: { threads: 8 }, recent: [{ at: 0, prompt_tokens: 128, cached_tokens: 64, completion_tokens: 11, decode_ms: 1000, prefill_ms: 500 }] };
  dashboard.update(s);
  assert.equal(root.querySelector('#dash-model').textContent, s.model);
  assert.equal(root.querySelector('#dash-model').children.length, 0);
  assert.equal(root.querySelector('#dash-prefill').textContent, '128.0');
  s.busy = 0; dashboard.update(s);
  assert.equal(root.querySelector('#dash-decode').textContent, '10.0');
  dashboard.update(null);
  assert.equal(root.querySelector('#dash-state').textContent, 'Offline');
  assert.match(root.querySelector('#dash-refresh').textContent, /last successful update/);
});

test('decode chart follows live changes over 60 seconds rather than completed-request averages', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  dashboard.update(s);
  assert.equal(chart('decode').children.some(e => e.tagName === 'polyline'), false, 'one measurement is a dot, not a fabricated flat line');
  assert.equal(chart('decode').children.some(e => e.tagName === 'circle'), true);
  sandbox.advanceTime(1000); s.live_tokens = 10; dashboard.update(s);
  sandbox.advanceTime(1000); s.live_tokens = 40; dashboard.update(s);
  sandbox.advanceTime(1000); s.live_tokens = 45; dashboard.update(s);
  assert.equal(root.querySelector('#dash-decode').textContent, '17.5', 'headline uses the last two seconds');
  assert.deepEqual(points('decode').map(p => p[1]), [55, 46, 37, 39.25], 'line rises and falls from prefill zero during one unfinished request');
  assert.match(chart('decode').attrs['aria-label'], /Scale: 0 to 50/);
  assert.ok(points('decode')[0][0] > 200, 'a few seconds of samples do not stretch across a minute');
  sandbox.advanceTime(1000); s.busy = 0; dashboard.update(s);
  assert.equal(points('decode').at(-1)[1], 55, 'idle zero is retained');
  sandbox.advanceTime(61000); dashboard.update(s);
  assert.equal(points('decode').length, 0, 'samples older than a minute expire');
  assert.equal(chart('decode').children.filter(e => e.tagName === 'circle').length, 1);
});

test('decode history survives Chat navigation without duplicate samples and handles uneven poll timing', () => {
  const { sandbox, root, dashboard, s, points } = dashboardEnv();
  dashboard.update(s, false);
  sandbox.advanceTime(1100); s.live_tokens = 11; dashboard.update(s, false);
  sandbox.advanceTime(1100); s.live_tokens = 55; dashboard.update(s, false);
  assert.equal(root.querySelector('#dash-state').textContent, '', 'hidden dashboard collects without rendering');
  dashboard.update(s);
  assert.equal(root.querySelector('#dash-decode').textContent, '26.5', 'two-second rate accounts for polls slightly longer than a second');
  const before = points('decode');
  const drawer = new Element('svg');
  dashboard.drawDecode(drawer);
  assert.equal(drawer.attrs['aria-label'], root.querySelector('#dash-decode-chart').attrs['aria-label']);
  assert.equal(drawer.children.find(e => e.tagName === 'polyline').attrs.points,
    root.querySelector('#dash-decode-chart').children.find(e => e.tagName === 'polyline').attrs.points,
    'the details drawer uses the same live history, time window and scale');
  dashboard.update(s);
  assert.deepEqual(points('decode'), before, 'opening the dashboard does not insert another sample');
  assert.equal(before.length, 3);
});

test('decode line stays connected through idle Chat polling, prefill, generation and stop', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  const tick = (ms, values) => { sandbox.advanceTime(ms); Object.assign(s, values); dashboard.update(s, false); };
  s.busy = 0;
  dashboard.update(s, false);
  tick(2600, {}); // Chat polls idle stats every 2.5 seconds, plus network time.
  tick(2600, {});
  tick(1000, { busy: 1, live_tokens: 0 }); // Prefill is known zero output.
  tick(1000, { live_tokens: 100 });
  tick(1000, { live_tokens: 200 });
  tick(1000, { busy: 0, requests: 1, completion_tokens: 200 });
  tick(2600, {});
  tick(1000, { busy: 1, live_tokens: 100 }); // First poll can already contain tokens.
  tick(1000, { live_tokens: 200 });
  dashboard.update(s);
  assert.equal(chart('decode').children.filter(e => e.tagName === 'polyline').length, 1);
  assert.equal(points('decode').length, 10, 'every observed idle, prefill and decode sample joins the same line');
  assert.deepEqual(points('decode').map(p => p[1]), [55, 55, 55, 55, 36.25, 17.5, 55, 55, 17.5, 17.5]);
  assert.equal(root.querySelector('#dash-decode').textContent, '100.0');
  const drawer = new Element('svg');
  dashboard.drawDecode(drawer);
  assert.equal(drawer.children.find(e => e.tagName === 'polyline').attrs.points,
    chart('decode').children.find(e => e.tagName === 'polyline').attrs.points);
});

test('request counter resets do not cut the decode line or invent a throughput spike', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  const tick = values => { sandbox.advanceTime(1000); Object.assign(s, values); dashboard.update(s); };
  dashboard.update(s);
  tick({ live_tokens: 100 });
  tick({ live_tokens: 200 });
  tick({ requests: 1, live_tokens: 800 });
  assert.equal(root.querySelector('#dash-decode').textContent, '—', 'wait for a new rate baseline after completion');
  tick({ live_tokens: 900 });
  assert.equal(root.querySelector('#dash-decode').textContent, '100.0');
  assert.equal(chart('decode').children.filter(e => e.tagName === 'polyline').length, 1);
  assert.deepEqual(points('decode').map(p => p[1]), [55, 17.5, 17.5, 17.5]);
});

test('server-wide throughput captures external replies completed between polls and overlapping requests', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  Object.assign(s, { busy: 0, output_tokens: 1000, reading: 0, generating: 0 });
  const tick = values => { sandbox.advanceTime(1000); Object.assign(s, values); dashboard.update(s); };
  dashboard.update(s);
  tick({ output_tokens: 1040, live_tokens: 40, requests: 1 });
  assert.equal(dashboard.rate, 40, 'a short external request completed while both polls saw idle');
  assert.equal(root.querySelector('#dash-decode').textContent, '40.0');
  assert.equal(root.querySelector('#dash-decode-label').textContent, 'Live output');
  tick({ busy: 2, reading: 1, generating: 1, output_tokens: 1100, live_tokens: 60 });
  assert.equal(dashboard.rate, 50);
  assert.equal(root.querySelector('#dash-state').textContent, '1 reading · 1 generating');
  tick({ busy: 1, reading: 0, generating: 1, requests: 2, output_tokens: 1160, live_tokens: 120 });
  assert.equal(dashboard.rate, 60, 'finishing one parallel request does not reset the rate');
  tick({ busy: 0, generating: 0, requests: 3, output_tokens: 1200, live_tokens: 160 });
  assert.equal(dashboard.rate, 50);
  tick({ busy: 1, reading: 1, output_tokens: 1200, live_tokens: 0 });
  assert.equal(root.querySelector('#dash-state').textContent, 'Reading');
  tick({});
  assert.equal(dashboard.rate, 0, 'reading without new output settles at zero');
  assert.equal(chart('decode').children.filter(e => e.tagName === 'polyline').length, 1);
  assert.equal(points('decode').length, 7);
  dashboard.update(null);
  tick({ output_tokens: 5000, live_tokens: 3800, reading: 0, generating: 1 });
  assert.equal(dashboard.rate, null, 'output produced while disconnected does not create a spike');
  tick({ output_tokens: 5010 });
  assert.equal(dashboard.rate, 10);
  tick({ output_tokens: 0, live_tokens: 0 });
  assert.equal(points('decode').length, 0, 'a restarted token counter clears the history');
});

test('activity labels show reading, generating, mixed work, loading and idle independently of old tokens', () => {
  const { SparkDashboard } = env();
  const s = { model: 'Model', busy: 2, reading: 2, generating: 0, live_tokens: 100 };
  assert.equal(SparkDashboard.activity(s), 'Reading 2 prompts');
  Object.assign(s, { reading: 0, generating: 2 });
  assert.equal(SparkDashboard.activity(s), 'Generating 2 replies');
  Object.assign(s, { busy: 1, generating: 1, live_tokens: 0 });
  assert.equal(SparkDashboard.activity(s), 'Generating', 'decoding starts before the first output token');
  s.loading = true;
  assert.equal(SparkDashboard.activity(s), 'Loading model');
  Object.assign(s, { loading: false, busy: 0, generating: 0 });
  assert.equal(SparkDashboard.activity(s), 'Ready');
  s.unloaded = true;
  assert.equal(SparkDashboard.activity(s), 'Unloaded');
  assert.equal(SparkDashboard.activity(null), 'Offline');
});

test('stopping within the same sample second records zero immediately, and reconnecting idle breaks the line', () => {
  const { sandbox, dashboard, s, chart, points } = dashboardEnv();
  dashboard.update(s);
  sandbox.advanceTime(1000); s.live_tokens = 100; dashboard.update(s);
  sandbox.advanceTime(100); s.busy = 0; s.requests = 1; dashboard.update(s);
  assert.equal(points('decode').at(-1)[1], 55);
  dashboard.update(null);
  sandbox.advanceTime(100); dashboard.update(s);
  assert.equal(chart('decode').children.filter(e => e.tagName === 'circle').length, 1, 'reconnected idle zero is separate from the prior segment');
  sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(chart('decode').children.filter(e => e.tagName === 'polyline').length, 2);
});

test('decode graph breaks on missing observations and resets on model changes and restarts', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  const tick = tokens => { sandbox.advanceTime(1000); s.live_tokens = tokens; dashboard.update(s); };
  dashboard.update(s); tick(10); tick(40);
  assert.equal(points('decode').length, 3);
  dashboard.update(null); tick(200); tick(210);
  assert.equal(chart('decode').children.filter(e => e.tagName === 'circle').length, 1, 'reconnection starts a separate segment');
  s.requests = 1; tick(500);
  assert.equal(root.querySelector('#dash-decode').textContent, '—', 'completed requests cannot produce a counter-reset spike');
  tick(510);
  assert.equal(root.querySelector('#dash-decode').textContent, '10.0');
  sandbox.advanceTime(10000); s.live_tokens = 1000; dashboard.update(s);
  assert.equal(root.querySelector('#dash-decode').textContent, '—', 'a hidden tab or delayed poll does not invent a live rate');
  tick(1010);
  s.model = 'Other model'; tick(0);
  assert.equal(points('decode').length, 0);
  tick(10); tick(30);
  assert.equal(points('decode').length, 3);
  dashboard.update(null); s.uptime_s = 1; s.requests = 0; tick(0);
  assert.equal(points('decode').length, 0, 'restarting the same model clears old history even after a disconnect');
});

test('prefill graph uses real timestamps, excludes stale/model-mismatched data and shows a single measurement as a dot', () => {
  const { sandbox, root, dashboard, s, chart, points } = dashboardEnv();
  const now = sandbox.Date.now();
  const request = (ago, prompt, ms, extra = {}) => ({ at: (now - ago) / 1000, model: s.model, prompt_tokens: prompt, cached_tokens: 0, completion_tokens: 11, decode_ms: 1000, prefill_ms: ms, ...extra });
  s.busy = 0;
  s.recent = [request(90000, 10000, 1000), request(40000, 100, 1000)];
  dashboard.update(s);
  assert.equal(points('prefill').length, 0);
  assert.equal(chart('prefill').children.filter(e => e.tagName === 'circle').length, 1);
  s.recent.push(request(20000, 200, 500), request(10000, 50000, 1000, { model: 'Unrelated model' }), request(1000, 1000, 1000, { cached_tokens: 1000 }));
  dashboard.update(s);
  assert.deepEqual(points('prefill'), [[77, 46], [148.5, 19]], 'only the two actual measurements are plotted at their times');
  assert.match(chart('prefill').attrs['aria-label'], /Scale: 0 to 500/);
  assert.equal(root.querySelector('#dash-prefill-scale').textContent, '500 tok/s');
  assert.equal(root.querySelector('#dash-prefill-scale').hidden, false);
  assert.equal(root.querySelector('#dash-prefill-empty').hidden, true);
  assert.equal(chart('prefill').children.some(e => e.tagName === 'text'), false, 'labels stay out of the stretched SVG');
  assert.match(root.querySelector('#dash-refresh').textContent, /completed prompt averages/);
  sandbox.advanceTime(61000); dashboard.update(s);
  assert.equal(points('prefill').length, 0);
  assert.equal(root.querySelector('#dash-prefill-empty').hidden, false, 'an empty chart says it has no measurements');
  assert.equal(root.querySelector('#dash-prefill-scale').hidden, true, 'an empty chart shows no scale');
});

test('System keeps five resource cards, includes Spark in total RAM, and does not invent missing telemetry', () => {
  const { root, dashboard, s } = dashboardEnv(), GiB = 2 ** 30;
  s.system = { ram_total: 32 * GiB, ram_used: 16 * GiB, rss: 8 * GiB, cpu_pct: 0 };
  dashboard.update(s);
  const memory = root.querySelector('#dash-resources');
  assert.equal(memory.children.length, 5);
  assert.deepEqual(memory.children.map(r => r.children[0].children[0].textContent), ['CPU', 'GPU', 'RAM', 'VRAM', 'SSD']);
  const [cpu, gpu, ram, vram, ssd] = memory.children;
  assert.equal(cpu.children[1].textContent, '0%', 'measured idle remains distinguishable from unavailable');
  for (const r of [gpu, vram, ssd]) assert.equal(r.children[1].textContent, '—');
  assert.equal(ram.children[1].textContent, '16.0 / 32.0 GiB');
  assert.match(ram.title, /Spark 8.0 GiB included in system use/);
  assert.match(descendants(ram).find(e => e.tagName === 'svg').attrs['aria-label'], /50.0% used/);
  s.system.rss = 20 * GiB; dashboard.update(s);
  assert.equal(ram.children[1].textContent, '16.0 / 32.0 GiB', 'RSS never adds to system RAM use');
  assert.match(ram.title, /Spark 20.0 GiB/);
  s.system.rss = 0; dashboard.update(s);
  assert.match(ram.title, /Spark 0.0 GiB/);
  delete s.system.rss; dashboard.update(s);
  assert.doesNotMatch(ram.title, /Spark/);
  delete s.system.ram_used; dashboard.update(s);
  assert.equal(ram.children[1].textContent, '—', 'missing RAM use is not replaced with zero');
});

test('System histories retain real timestamps, sample in Chat, break on missing data, and expire', () => {
  const { sandbox, root, dashboard, s } = dashboardEnv();
  const resource = i => root.querySelector('#dash-resources').children[i];
  const lines = i => descendants(resource(i)).filter(e => e.tagName === 'polyline');
  const circles = i => descendants(resource(i)).filter(e => e.tagName === 'circle');
  s.system.cpu_pct = 0; dashboard.update(s, false);
  assert.equal(resource(0).children[1].textContent, '—', 'hidden collection does not render');
  sandbox.advanceTime(2500); s.system.cpu_pct = 100; dashboard.update(s, false); dashboard.update(s);
  assert.equal(lines(0).length, 1);
  assert.deepEqual(lines(0)[0].attrs.points.split(' ').map(p => p.split(',').map(Number)), [[210.83, 55], [220, 1]], 'fixed percentage scale and real time axis');
  assert.equal(lines(0)[0].attrs.fill, 'none');
  assert.equal(descendants(resource(0)).some(e => e.tagName === 'linearGradient'), false);
  sandbox.advanceTime(1000); delete s.system.cpu_pct; dashboard.update(s);
  sandbox.advanceTime(1000); s.system.cpu_pct = 50; dashboard.update(s);
  assert.equal(lines(0).length, 1); assert.equal(circles(0).length, 1, 'missing reading breaks the trace');
  sandbox.advanceTime(6000); s.system.cpu_pct = 60; dashboard.update(s);
  assert.equal(circles(0).length, 2, 'long polling gaps are not connected');
  dashboard.update(null);
  assert.equal(resource(0).children[1].textContent, '—');
  assert.equal(root.querySelector('#dash-system-state').textContent, 'Offline');
  sandbox.advanceTime(61000); dashboard.update(s);
  assert.equal(lines(0).length, 0); assert.equal(circles(0).length, 1, 'old samples expire');
  root.querySelector('#dash-system-300').events.click();
  assert.equal(root.querySelector('#dash-system-range').textContent, 'Last 5 minutes');
  assert.equal(lines(0).length, 1, 'longer range reveals retained history');
  s.uptime_s = 0; sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(lines(0).length, 0, 'server restart clears old hardware history');
});

test('System pause freezes readings and timeline while collecting new samples; resume catches up', () => {
  const { sandbox, root, dashboard, s } = dashboardEnv();
  const resource = root.querySelector('#dash-resources').children[0], pause = root.querySelector('#dash-system-pause');
  s.system.cpu_pct = 25; dashboard.update(s); pause.events.click();
  assert.equal(pause.title, 'Resume'); assert.equal(pause.attrs['aria-pressed'], 'true');
  sandbox.advanceTime(1000); s.system.cpu_pct = 90; dashboard.update(s);
  assert.equal(resource.children[1].textContent, '25%');
  assert.equal(root.querySelector('#dash-system-state').textContent, 'Paused');
  sandbox.advanceTime(301000); dashboard.update(s);
  assert.equal(resource.children[1].textContent, '25%', 'paused snapshot survives rolling-history pruning');
  pause.events.click();
  assert.equal(resource.children[1].textContent, '90%');
  assert.equal(pause.attrs['aria-pressed'], 'false');
  assert.equal(root.querySelector('#dash-system-state').textContent, 'Live');
});

test('opening Dashboard does not timestamp old stats as new telemetry; keyboard inspection is synchronized', () => {
  const { sandbox, root, dashboard, s } = dashboardEnv();
  const resources = root.querySelector('#dash-resources').children;
  const cpu = resources[0], gpu = resources[1];
  const svg = descendants(cpu).find(e => e.tagName === 'svg');
  const tip = r => descendants(r).find(e => e.className === 'resource-tip');
  const key = name => svg.events.keydown({ key: name, preventDefault() {} });
  s.system = { cpu_pct: 25, gpus: [{ id: 'gpu0', name: 'GPU', utilization: 80 }] }; dashboard.update(s);
  sandbox.advanceTime(1000); s.system.cpu_pct = 50; s.system.gpus[0].utilization = 90; dashboard.update(s);
  key('ArrowLeft');
  assert.match(tip(cpu).textContent, /25.0%/); assert.match(tip(gpu).textContent, /80.0%/);
  assert.equal(tip(cpu).hidden, false); assert.match(svg.attrs['aria-label'], /25.0%/);
  key('End'); assert.match(tip(cpu).textContent, /50.0%/);
  key('Escape'); assert.equal(tip(cpu).hidden, true); assert.equal(tip(gpu).hidden, true);
  sandbox.advanceTime(10000); dashboard.update(s, true, false);
  assert.equal(cpu.children[1].textContent, '—', 'navigation cannot revive stale readings');
  assert.equal(root.querySelector('#dash-system-state').textContent, 'Waiting');
  sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(cpu.children[1].textContent, '50%');
  const lines = descendants(cpu).filter(e => e.tagName === 'polyline');
  assert.equal(lines[0].attrs.points.split(' ').length, 2, 'fresh observation follows a gap, not a fake navigation sample');
});

test('System GPU and SSD use actual telemetry, and device/capacity changes break the line', () => {
  const { sandbox, root, dashboard, s } = dashboardEnv();
  const resources = root.querySelector('#dash-resources').children;
  const lines = i => descendants(resources[i]).filter(e => e.tagName === 'polyline');
  s.device = 'Active GPU'; s.vram = [12 * 2 ** 30, 24 * 2 ** 30];
  s.system = { gpus: [{ id: 'a', name: 'Other GPU', utilization: 90 }, { id: 'b', name: 'Active GPU', utilization: 30 }], ssd_pct: 0, ssd_device: 'nvme0n1' };
  dashboard.update(s);
  assert.equal(resources[1].children[1].textContent, '30%');
  assert.match(resources[1].title, /Active GPU: Active GPU/);
  assert.equal(resources[4].children[1].textContent, '0%');
  sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(lines(1).length, 1); assert.equal(lines(3).length, 1); assert.equal(lines(4).length, 1);
  s.device = 'Other GPU'; s.vram = [6 * 2 ** 30, 12 * 2 ** 30]; s.system.ssd_device = 'nvme1n1';
  sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(resources[1].children[1].textContent, '90%');
  for (const i of [1, 3, 4]) assert.equal(lines(i)[0].attrs.points.split(' ').length, 2, 'new device/capacity starts a separate trace');
  s.system.gpus[0].utilization = NaN; s.system.gpus[1].utilization = null; s.system.ssd_pct = -1;
  sandbox.advanceTime(1000); dashboard.update(s);
  assert.equal(resources[1].children[1].textContent, '—'); assert.equal(resources[4].children[1].textContent, '—');
});

test('VRAM falls back to the driver reading when no model is loaded', () => {
  const { root, dashboard, s } = dashboardEnv();
  const vram = root.querySelector('#dash-resources').children[3];
  delete s.vram; s.unloaded = true;
  s.system = { gpus: [{ id: 'nvidia:0', name: 'GPU', utilization: 0, memory_used: 1.5 * 2 ** 30, memory_total: 16 * 2 ** 30 }] };
  dashboard.update(s);
  assert.equal(vram.children[1].textContent, '1.5 / 16.0 GiB');
  s.vram = [12 * 2 ** 30, 16 * 2 ** 30]; s.unloaded = false;
  dashboard.update(s);
  assert.equal(vram.children[1].textContent, '12.0 / 16.0 GiB', 'the loaded model\'s reading comes first');
});

test('chat sidebar follows the selected conversation and ignores server-wide requests', () => {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const nodes = new Map(['sample', 'legend', 'ctxpct', 'reply-model', 'reply-runtime', 'model-scope', 'reply-sampler', 'lastat', 'dec', 'ttft', 'elapsed', 'lastinfo', 'reply-title'].map(id => [id, new Element('div')]));
  const sandbox = {
    cur: null, liveReply: null, lastStats: { model: 'Current model', ctx: 4096, recent: [{ prompt_tokens: 999999 }] },
    $: id => { assert(nodes.has(id), id); return nodes.get(id); },
    el: tag => new Element(tag), num: n => String(n), secs: s => s + ' s', ago: () => 'just now',
    dl: rows => JSON.stringify(rows),
  };
  vm.createContext(sandbox);
  vm.runInContext(html.slice(html.indexOf('function updateReplyProgress('), html.indexOf('const dashboard =')), sandbox);
  vm.runInContext(html.match(/function quantization\(file\) \{[^\n]+/)[0], sandbox);
  const chat = (prompt, reply) => ({ msgs: [{ role: 'assistant', stats: {
    prompt_tokens: prompt, cached_tokens: 20, completion_tokens: reply, ctx: 1000,
    decode_ms: 1000, ttft_ms: 250, at: 10, finish: 'stop',
  } }] });
  sandbox.cur = chat(100, 11);
  Object.assign(sandbox.cur.msgs[0].stats, { model: 'Saved model', runtime: { file: 'weights-Q4_K_M', backend: 'cpu' }, sampling: { seed: 0, temperature: 0, max_tokens: 512 } });
  sandbox.chatDetails();
  assert.equal(nodes.get('reply-model').textContent, 'Saved model');
  assert.equal(nodes.get('reply-runtime').textContent, 'Q4_K_M · CPU');
  assert.match(nodes.get('reply-sampler').innerHTML, /"Seed",0/);
  assert.equal(nodes.get('ctxpct').textContent, '11% used');
  assert.equal(nodes.get('dec').textContent, '10.0');
  assert.match(nodes.get('lastinfo').innerHTML, /100 tokens/);
  sandbox.cur = chat(200, 21); sandbox.chatDetails();
  assert.equal(nodes.get('ctxpct').textContent, '22% used');
  assert.equal(nodes.get('dec').textContent, '20.0');
  assert.doesNotMatch(nodes.get('lastinfo').innerHTML, /999999/);
  sandbox.cur = { msgs: [{ role: 'assistant', content: 'An older reply' }] }; sandbox.chatDetails();
  assert.equal(nodes.get('dec').textContent, '–');
  assert.match(nodes.get('legend').innerHTML, /Loaded capacity<\/span>4096/);
  assert.match(nodes.get('legend').innerHTML, /Messages<\/span>1/);
  assert.match(nodes.get('legend').innerHTML, /Token usage unavailable/);
  assert.doesNotMatch(nodes.get('legend').innerHTML, /999999|Free/);
  assert.equal(nodes.get('ctxpct').textContent, '', 'unknown usage is not shown as zero percent');
  assert.equal(nodes.get('sample').attrs['aria-label'], 'Context capacity 4096 tokens; token usage unavailable');
  sandbox.lastStats.loading = true; sandbox.chatDetails();
  assert.doesNotMatch(nodes.get('legend').innerHTML, /4096/);
  assert.match(nodes.get('legend').innerHTML, /Load a model/);
  sandbox.lastStats = null; sandbox.chatDetails();
  assert.equal(nodes.get('dec').textContent, '–');
  const panel = html.slice(html.indexOf('<aside id="panel"'), html.indexOf('</aside>', html.indexOf('<aside id="panel"')));
  assert.doesNotMatch(panel, /id="(?:state|mname|minfo|totals|threads|meters|spark)"|Since start|System|Device|Speed history/);
  assert.match(panel, /Sampling values/); assert.match(panel, /Context window/); assert.match(panel, /Last reply/);
});

test('chat speed updates during generation from accepted-token progress and stays request-specific', () => {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const nodes = new Map(['reply-title', 'dec', 'ttft', 'elapsed', 'lastat', 'lastinfo'].map(id => [id, new Element('div')]));
  const chat = { msgs: [] }, other = { msgs: [] };
  const live = { chat, tokens: 0, decode_ms: 0, ttft_ms: 250 };
  const sandbox = { cur: chat, liveReply: live, performance,
    $: id => nodes.get(id), num: n => String(n), secs: s => s + ' s', ago: () => 'just now', dl: rows => JSON.stringify(rows),
  };
  vm.createContext(sandbox);
  for (const name of ['updateReplyProgress', 'replyDetails']) {
    vm.runInContext(html.match(new RegExp('function ' + name + '\\([^]*?\\n}'))[0], sandbox);
  }
  sandbox.replyDetails(); assert.equal(nodes.get('dec').textContent, '–');
  sandbox.updateReplyProgress(live, { completion_tokens: 1, decode_ms: 0 });
  sandbox.replyDetails(); assert.equal(nodes.get('dec').textContent, '–');
  // A packet can cover many tokens, including held UTF-8, reasoning and tool calls.
  sandbox.updateReplyProgress(live, { completion_tokens: 101, decode_ms: 500 });
  sandbox.replyDetails();
  assert.equal(nodes.get('dec').textContent, '200.0');
  assert.equal(nodes.get('reply-title').textContent, 'Current reply');
  assert.equal(nodes.get('ttft').textContent, '0.25 s');
  sandbox.updateReplyProgress(live, { completion_tokens: 121, decode_ms: 1000 });
  sandbox.replyDetails(); assert.equal(nodes.get('dec').textContent, '120.0');
  sandbox.updateReplyProgress(live, { completion_tokens: 50, decode_ms: 300 });
  sandbox.replyDetails(); assert.equal(nodes.get('dec').textContent, '120.0', 'old packets cannot rewind progress');
  sandbox.cur = other; sandbox.replyDetails();
  assert.equal(nodes.get('dec').textContent, '–', 'another chat never inherits the running request');
  sandbox.cur = chat; sandbox.replyDetails(); assert.equal(nodes.get('dec').textContent, '120.0');
  sandbox.liveReply = null;
  chat.msgs.push({ role: 'assistant', stats: { completion_tokens: 121, decode_ms: 1000, ttft_ms: 250, finish: 'abort' } });
  sandbox.replyDetails();
  assert.equal(nodes.get('dec').textContent, '120.0', 'interrupted replies keep the last measured speed');
  assert.equal(nodes.get('reply-title').textContent, 'Last reply');
  assert.match(nodes.get('lastinfo').innerHTML, /Stopped/);
});

test('a still-open chat stream updates sidebar speed before its final usage event', async () => {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const nodes = new Map(['reply-title', 'dec', 'ttft', 'elapsed', 'lastat', 'lastinfo', 'send'].map(id => [id, new Element('div')]));
  const text = { innerHTML: '', isConnected: false };
  nodes.set('msgs', { lastElementChild: { querySelector: selector => selector === '.body' ? text : null } });
  nodes.set('system', { value: '' }); nodes.set('tools', { checked: false });
  const chat = { msgs: [{ role: 'user', content: 'Hello' }] }, reads = [];
  let now = 1000, request;
  const sandbox = { cur: chat, liveReply: null, busy: null, lastStats: { ctx: 4096 },
    $: id => { assert(nodes.has(id), id); return nodes.get(id); },
    AbortController, TextDecoder, performance: { now: () => now },
    fetch: async (_, options) => {
      request = JSON.parse(options.body);
      return { ok: true, body: { getReader: () => ({ read: () => new Promise(resolve => reads.push(resolve)) }) } };
    },
    show() {}, save() {}, list() {}, stats() {}, composer() {}, drainQueue() {}, wire: () => [], headers: () => ({}),
    sampler: () => ({}), thinkingOptions: () => ({}), ic: () => '', status() {},
    num: n => String(n), secs: s => s + ' s', ago: () => 'just now', dl: rows => JSON.stringify(rows),
  };
  vm.createContext(sandbox);
  for (const name of ['updateReplyProgress', 'replyDetails']) {
    vm.runInContext(html.match(new RegExp('function ' + name + '\\([^]*?\\n}'))[0], sandbox);
  }
  sandbox.chatDetails = () => sandbox.replyDetails();
  vm.runInContext(html.slice(html.indexOf('async function reply('), html.indexOf('\nfunction drainQueue(')), sandbox);
  let completed = false;
  const running = sandbox.reply(false).then(() => { completed = true; });
  const flush = () => new Promise(resolve => setImmediate(resolve));
  await flush();
  assert.equal(request.stream_options.include_progress, true);
  async function send(event, at) {
    now = at;
    reads.shift()({ value: new TextEncoder().encode('data: ' + JSON.stringify(event) + '\n\n'), done: false });
    await flush();
  }
  await send({ model: 'Alias', spark_runtime: { file: 'weights-Q3_K_P', backend: 'cuda', ctx: 8192 }, choices: [{ delta: { reasoning_content: 'Consider it.' } }], spark_progress: { completion_tokens: 1, decode_ms: 0 } }, 1400);
  await send({ choices: [], spark_progress: { completion_tokens: 101, decode_ms: 500 } }, 1900);
  assert.equal(completed, false, 'generation is still waiting for more stream data');
  assert.equal(nodes.get('dec').textContent, '200.0');
  assert.equal(nodes.get('reply-title').textContent, 'Current reply');
  assert.equal(nodes.get('ttft').textContent, '0.4 s');
  await send({ choices: [{ delta: {}, finish_reason: 'stop' }], usage: { prompt_tokens: 20, completion_tokens: 111 }, timings: { predicted_ms: 1000 } }, 2400);
  reads.shift()({ done: true });
  await running;
  sandbox.replyDetails();
  assert.equal(nodes.get('dec').textContent, '110.0', 'final server timing replaces live progress');
  assert.equal(nodes.get('reply-title').textContent, 'Last reply');
  assert.equal(sandbox.liveReply, null);
  const saved = chat.msgs.at(-1).stats;
  assert.equal(saved.completion_tokens, 111);
  assert.equal(saved.model, 'Alias');
  assert.equal(saved.ctx, 8192);
  assert.equal(saved.runtime.backend, 'cuda');
  assert.equal(saved.elapsed_ms, 1400);
});

test('top status keeps reply progress and errors while falling back to server activity', () => {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const node = new Element('div'), sandbox = { $: () => node };
  vm.createContext(sandbox);
  vm.runInContext(html.slice(html.indexOf("let serverStatus ="), html.indexOf('// MCP tools.')), sandbox);
  vm.runInContext("serverStatus = 'Ready'; renderStatus();", sandbox);
  assert.equal(node.textContent, 'Ready');
  vm.runInContext("status('Thinking…'); serverStatus = 'Generating'; renderStatus();", sandbox);
  assert.equal(node.textContent, 'Thinking…');
  vm.runInContext("status('Request failed', true); serverStatus = 'Offline'; renderStatus();", sandbox);
  assert.equal(node.textContent, 'Request failed'); assert.equal(node.className, 'bad');
  vm.runInContext("status('');", sandbox);
  assert.equal(node.textContent, 'Offline'); assert.equal(node.className, '');
});

function navigationEnv() {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const classes = () => {
    const set = new Set();
    return { add: (...names) => names.forEach(n => set.add(n)), remove: (...names) => names.forEach(n => set.delete(n)),
      contains: name => set.has(name), toggle(name, on = !set.has(name)) { if (on) set.add(name); else set.delete(name); } };
  };
  const nodes = new Map();
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    const node = new Element('div'); node.value = ''; node.open = false;
    node.removeAttribute = key => delete node.attrs[key];
    node.focus = () => { node.focused = true; };
    node.close = () => { node.open = false; }; node.showModal = () => { node.open = true; };
    Object.defineProperty(node, 'classList', { value: classes() });
    nodes.set(id, node);
  }
  const links = (attribute, values) => values.map(value => {
    const e = new Element('a'); e.dataset = { [attribute]: value }; e.removeAttribute = key => delete e.attrs[key]; return e;
  });
  const primary = links('view', ['monitor', 'chat', 'logs', 'settings']);
  const settings = links('settingsSection', ['models', 'replies', 'tools', 'connection']);
  const values = new Map(), listeners = new Map();
  let polls = 0, draws = 0, aborts = 0;
  const sandbox = {
    SETTINGS_SECTIONS: ['models', 'replies', 'tools', 'connection'],
    settingsSection: 'models', dashboardVisible: false,
    lastStats: fixture(), dashboard: { update() { draws++; } }, logs: { setVisible() {} },
    $: id => { assert(nodes.has(id), 'existing element: ' + id); return nodes.get(id); },
    stats: () => polls++, busy: { abort() { aborts++; } },
    store: { set: (key, value) => values.set(key, value) },
    document: { body: { classList: classes() }, title: 'Spark',
      querySelectorAll: selector => ({ '[data-view]': primary, '[data-settings-section]': settings })[selector],
      addEventListener: (type, cb) => listeners.set(type, cb),
      documentElement: { dataset: { tint: 'lagoon' } } },
    location: { pathname: '/' }, history: { pushState(_, __, url) { sandbox.location.pathname = url; } },
  };
  vm.createContext(sandbox);
  for (const name of ['closeContext', 'openContext', 'openSettings', 'showSection', 'sectionRoute', 'restoreSection']) {
    vm.runInContext(html.match(new RegExp('function ' + name + '\\([^]*?\\n}'))[0], sandbox);
  }
  return { sandbox, nodes, primary, settings, values, html, listeners, polls: () => polls, draws: () => draws, aborts: () => aborts };
}

test('rail navigation changes context without interrupting replies or remounting drafts and settings', () => {
  const { sandbox: s, nodes, primary, polls, draws, aborts } = navigationEnv();
  const draft = nodes.get('input'), temperature = nodes.get('temp');
  draft.value = 'Unsent message'; temperature.value = '0.9';
  s.openContext();
  s.showSection('monitor');
  assert.equal(nodes.get('dashboard').hidden, false);
  assert.equal(nodes.get('chat-history').hidden, true);
  assert.equal(nodes.get('side').hidden, true);
  assert.equal(nodes.get('settings-nav').hidden, true);
  assert.equal(nodes.get('settings').hidden, true);
  assert.equal(s.location.pathname, '/monitor');
  assert.equal(primary[0].attrs['aria-current'], 'page');
  assert.equal(s.document.body.classList.contains('showside'), false);
  assert.equal(nodes.get('menu').attrs['aria-expanded'], 'false');
  s.showSection('chat');
  assert.equal(nodes.get('dashboard').hidden, true);
  assert.equal(nodes.get('chat-history').hidden, false);
  assert.equal(nodes.get('side').hidden, false);
  assert.equal(s.location.pathname, '/chat');
  assert.equal(nodes.get('input'), draft); assert.equal(draft.value, 'Unsent message');
  assert.equal(nodes.get('temp'), temperature); assert.equal(temperature.value, '0.9');
  assert.equal(s.document.documentElement.dataset.tint, 'lagoon');
  assert.equal(aborts(), 0); assert.equal(polls(), 2); assert.equal(draws(), 1);
  assert.equal(primary.filter(a => a.attrs['aria-current']).length, 1);
});

test('settings categories share the main pane; chat instructions remain a separate dialog', () => {
  const { sandbox: s, nodes, settings, values, html } = navigationEnv();
  assert.match(html, /data-settings-section="replies"[^>]*>Chat</);
  assert.match(html, /data-settings-section="connection"[^>]*>Access/);
  assert.match(html, /id="chat-history"[\s\S]*id="exall"[\s\S]*id="settings-nav"/);
  assert.match(html, /id="chat-export"[\s\S]*id="exmd"[\s\S]*id="settings"/);
  for (const name of s.SETTINGS_SECTIONS) {
    s.openSettings(name);
    assert.equal(nodes.get('settings').hidden, false);
    assert.equal(nodes.get('settings-nav').hidden, false);
    assert.equal(nodes.get('side').hidden, false);
    assert.equal(nodes.get('chat-history').hidden, true);
    assert.equal(s.location.pathname, '/settings/' + (name === 'connection' ? 'connections' : name));
    assert.equal(values.get('settings.section'), name);
    assert.deepEqual(s.SETTINGS_SECTIONS.filter(n => !nodes.get('settings-' + n).hidden), [name]);
    assert.equal(settings.filter(a => a.attrs['aria-current']).length, 1);
    assert.equal(nodes.get('settings-system').open, false);
  }
  s.showSection('chat'); s.openSettings('system');
  assert.equal(nodes.get('settings-system').open, true);
  assert.equal(s.location.pathname, '/chat');
  s.showSection('monitor'); assert.equal(nodes.get('settings-system').open, false);
});

test('runtime edits apply only on request and calibration reuses pending settings it does not tune', async () => {
  const { sandbox: s, nodes, html } = navigationEnv();
  const submitted = [];
  let fail = false;
  Object.assign(s, {
    known: [{ id: 'one', loaded: true }, { id: 'two', loaded: false }], modelsGeneration: 0,
    drop() {}, setv: (id, value) => { nodes.get(id).value = value; }, modelFilePath: () => nodes.get('path').value,
    status() {}, api: async (route, body) => {
      assert.equal(route, '/api/load');
      submitted.push(JSON.parse(JSON.stringify(body)));
      if (fail) throw Error('Load failed');
    },
  });
  for (const node of nodes.values()) {
    node.dataset = {};
    node.sync = () => {};
    node.checkValidity = () => true;
  }
  vm.runInContext(html.slice(html.indexOf('// Keep runtime edits in this page'), html.indexOf('// Files loaded by path:')), s);
  s.models = () => {};
  const applied = { ctx: 4096, kv: 'f16', mtp: 0, chunk: 1024, gpu: true, calibrated: false };
  s.showOpts(applied);
  const edit = (id, value) => {
    const node = nodes.get(id); node.value = value; node.events.input();
  };
  edit('ectx', '8192'); edit('ekv', 'q8'); edit('emtp', '3'); edit('echunk', '256');
  assert.equal(nodes.get('enote').textContent, 'Unapplied changes.');
  nodes.get('model').value = 'two';
  await nodes.get('model').onchange();
  assert.deepEqual(submitted.pop(), { model: 'two' });
  assert.equal(nodes.get('ectx').dataset.dirty, '1');
  nodes.get('path').value = '/models/extra.gguf';
  edit('ectx', '8192');
  assert.equal(nodes.get('load-file-with-edits').hidden, false);
  fail = true;
  await s.load('two', { mode: 'apply' });
  assert.deepEqual(submitted.pop(), { model: 'two', options: { ctx: 8192, kv: 'q8', mtp: 3, chunk: 256 } });
  assert.equal(nodes.get('ectx').dataset.dirty, '1');
  fail = false;
  await s.load('two', { mode: 'calibrate' });
  assert.deepEqual(submitted.pop(), { model: 'two', calibrate: true, options: { ctx: 8192, kv: 'q8' } });
  assert.equal(nodes.get('ectx').dataset.dirty, undefined);
  s.showOpts(applied);
  edit('ectx', '2048');
  nodes.get('ereset').onclick();
  assert.equal(nodes.get('ectx').value, '4096');
  assert.equal(nodes.get('eapply').disabled, true);
});

test('memory reserves: the note says what they leave Spark, and an edited RAM reserve is sent as ram_margin', async () => {
  const { sandbox: s, nodes, html } = navigationEnv();
  const submitted = [], G = 2 ** 30;
  Object.assign(s, {
    known: [{ id: 'one', loaded: true }], modelsGeneration: 0,
    drop() {}, setv: (id, value) => { nodes.get(id).value = value; }, modelFilePath: () => '',
    status() {}, api: async (route, body) => { submitted.push(JSON.parse(JSON.stringify(body))); },
    gb: n => n >= 2 ** 30 ? (n / 2 ** 30).toFixed(1) + ' GB' : (n / 2 ** 20).toFixed(0) + ' MB',
    lastStats: { system: { ram_total: 32 * G }, vram: [2 * G, 16 * G] },
  });
  for (const node of nodes.values()) {
    node.dataset = {};
    node.sync = () => {};
    node.checkValidity = () => true;
  }
  vm.runInContext(html.slice(html.indexOf('// Keep runtime edits in this page'), html.indexOf('// Files loaded by path:')), s);
  s.models = () => {};
  const note = () => nodes.get('memory-note').textContent;
  // --max-ram from the command line: the note names the cap.
  s.showOpts({ ctx: 4096, kv: 'f16', gpu: true, calibrated: true, ram_margin: 512, max_ram: 16384, vram_margin: '1024' });
  assert.equal(nodes.get('vram-reserve').hidden, false);
  assert.equal(note(), 'Spark uses up to 16.0 GB of 32.0 GB RAM and 15.0 GB of 16.0 GB VRAM; the rest stays free for other programs.'
    + ' RAM is capped by --max-ram; a reserve set here replaces the cap.');
  // An edited reserve replaces the cap in the note at once, and is the only option sent.
  const node = nodes.get('eram'); node.value = '8192'; node.events.input();
  assert.equal(note(), 'Spark uses up to 24.0 GB of 32.0 GB RAM and 15.0 GB of 16.0 GB VRAM; the rest stays free for other programs.');
  await s.load('one', { mode: 'apply' });
  assert.deepEqual(submitted.pop(), { model: 'one', options: { ram_margin: 8192 } });
  // CPU mode: no VRAM reserve, and the RAM reserve still applies.
  s.showOpts({ ctx: 4096, kv: 'f16', gpu: false, ram_margin: 2048, max_ram: 0, vram_margin: '512' });
  assert.equal(nodes.get('vram-reserve').hidden, true);
  assert.equal(nodes.get('enote').textContent, 'CPU mode. Only context and RAM reserve apply.');
  assert.equal(note(), 'Spark uses up to 30.0 GB of 32.0 GB RAM; the rest stays free for other programs.');
});

test('Monitor shows telemetry and Logs has the request list', () => {
  const { sandbox: s, nodes, html, aborts } = navigationEnv();
  const rail = html.slice(html.indexOf('<nav id="rail"'), html.indexOf('</nav>', html.indexOf('<nav id="rail"')));
  assert.deepEqual([...rail.matchAll(/ data-view="([^"]+)"/g)].map(m => m[1]), ['monitor', 'chat', 'logs', 'settings']);
  assert.doesNotMatch(html, /data-monitor-section|id="monitor-nav"|id="dash-request-card"/);
  s.showSection('monitor');
  assert.equal(nodes.get('side').hidden, true);
  assert.equal(nodes.get('menu').hidden, true);
  for (const panel of ['dash-rates', 'dash-system-card', 'dash-expert-card']) {
    assert.equal(nodes.get(panel).hidden, false);
  }
  s.showSection('logs');
  assert.equal(s.location.pathname, '/logs');
  assert.equal(nodes.get('logs').hidden, false);
  assert.ok(nodes.has('logs-rows'));
  assert.equal(nodes.get('dashboard').hidden, true);
  assert.equal(nodes.get('side').hidden, true);
  assert.equal(aborts(), 0);
});

test('reload and browser history restore deep-linked sections and legacy Dashboard destinations', () => {
  const { sandbox: s, nodes } = navigationEnv();
  for (const [path, view, subsection] of [
    ['/', 'monitor'], ['/dashboard/', 'monitor'], ['/chat/', 'chat'], ['/logs', 'logs'],
    ['/monitor/system', 'monitor'], ['/monitor/experts/', 'monitor'], ['/monitor/requests', 'monitor'],
    ['/settings/models', 'settings', 'models'], ['/settings/replies/', 'settings', 'replies'],
    ['/settings/tools', 'settings', 'tools'], ['/settings/connections', 'settings', 'connection'],
  ]) {
    s.location.pathname = path; s.restoreSection(false);
    assert.equal(s.location.pathname, path, 'restoring history must not push another entry');
    assert.equal(s.document.body.classList.contains('view-' + view), true);
    if (view === 'settings') assert.equal(nodes.get('settings-' + subsection).hidden, false);
    if (view === 'monitor') assert.equal(nodes.get('side').hidden, true);
  }
});

test('only explicit navigation links change sections; chart clicks and modified links stay untouched', () => {
  const { sandbox: s, nodes, listeners, html } = navigationEnv();
  s.window = { matchMedia: () => ({ matches: true }) };
  const start = html.indexOf('// Navigation events only come from explicit section links');
  vm.runInContext(html.slice(start, html.indexOf("$('new').addEventListener", start)), s);
  const click = listeners.get('click');
  let prevented = 0;
  const event = link => ({ target: { closest: () => link }, button: 0, preventDefault() { prevented++; } });
  s.showSection('monitor');
  click(event(null)); // An SVG chart, its samples and legends have no section-link ancestor.
  assert.equal(s.location.pathname, '/monitor'); assert.equal(prevented, 0);
  const settingsLink = { dataset: { view: 'settings' } };
  click({ ...event(settingsLink), metaKey: true });
  click({ ...event(settingsLink), ctrlKey: true });
  click({ ...event(settingsLink), button: 1 });
  assert.equal(s.location.pathname, '/monitor'); assert.equal(prevented, 0);
  click(event(settingsLink));
  assert.equal(s.location.pathname, '/settings/models');
  assert.equal(s.document.body.classList.contains('showside'), true, 'a mobile rail selection reveals its context');
  assert.equal(nodes.get('menu').attrs['aria-expanded'], 'true');
  click(event({ dataset: { settingsSection: 'replies' } }));
  assert.equal(s.location.pathname, '/settings/replies');
  assert.equal(s.document.body.classList.contains('showside'), false, 'a context choice reveals its content');
  assert.equal(nodes.get('context-backdrop').hidden, true);
  assert.equal(prevented, 2);
});

test('chat details stay visible in Chat and cannot be opened in Monitor or Settings', () => {
  const { sandbox: s } = navigationEnv();
  for (const section of ['monitor', 'chat', 'settings', 'chat']) {
    s.showSection(section);
    const inChat = section === 'chat';
    assert.equal(s.document.body.classList.contains('details-pinned'), inChat);
  }
});

test('Logs sends the current browser key and Monitor hides telemetry when access is denied', async () => {
  const { sandbox: s, nodes, html } = navigationEnv();
  const sent = [];
  s.SparkLogs = { mount: (_, load) => ({ load }) };
  s.fetch = async (path, { headers, signal }) => {
    sent.push({ path, headers: { ...headers }, signal });
    return { ok: true, json: async () => ({ requests: [] }) };
  };
  vm.runInContext(html.slice(html.indexOf('const headers ='), html.indexOf('let serverStatus =')), s);
  vm.runInContext(html.match(/^const logs = SparkLogs\.mount.*;$/m)[0], s);
  const signal = new AbortController().signal;
  await vm.runInContext("logs.load('/api/logs')", s);
  assert.equal(sent[0].headers.Authorization, undefined);
  nodes.get('key').value = 'example-admin-key';
  s.signal = signal;
  await vm.runInContext("logs.load('/api/logs/example', signal)", s);
  assert.equal(sent[1].headers.Authorization, 'Bearer example-admin-key');
  assert.equal(sent[1].signal, signal);

  vm.runInContext(html.match(/function showMonitorAccess\([^]*?\n}/)[0], s);
  assert.equal(s.showMonitorAccess({ status: 401, message: 'Missing or wrong API key.' }), true);
  assert.equal(nodes.get('dash-overview').hidden, true);
  assert.equal(nodes.get('dash-expert-card').hidden, true);
  assert.equal(nodes.get('dash-key-link').hidden, false);
  assert.equal(s.showMonitorAccess(), false);
  assert.equal(nodes.get('dash-overview').hidden, false);
});

test('Logs polls the selected request, renders text as text, and stops polling when hidden', async () => {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const root = new Element('section');
  for (const [, id] of html.matchAll(/id="(logs-[^"]+)"/g)) {
    const node = new Element('div');
    node.setAttribute('id', id);
    node.dataset = {};
    root.append(node);
  }
  const $ = id => root.querySelector('#logs-' + id);
  $('filter').value = 'all';
  const timers = new Map();
  let nextTimer = 0;
  const sandbox = {
    window: {}, AbortController,
    document: {
      hidden: false,
      addEventListener() {},
      createElement(tag) { const node = new Element(tag); node.dataset = {}; return node; },
    },
    setTimeout(fn) { timers.set(++nextTimer, fn); return nextTimer; },
    clearTimeout(id) { timers.delete(id); },
  };
  vm.createContext(sandbox);
  vm.runInContext(fs.readFileSync(path.join(web, 'logs.js'), 'utf8'), sandbox);
  const row = { id: 'one', at: 1700000000000, model: 'Example', route: '/v1/messages', client: 'api',
    status: 'generating', finish: '', completion_tokens: 0 };
  const requests = [];
  let output = '', denied = false;
  const page = sandbox.window.SparkLogs.mount(root, async request => {
    requests.push(request);
    if (denied) throw Object.assign(Error('Missing or wrong API key.'), { status: 401 });
    if (request === '/api/logs') return { requests: [{ ...row }], history_limit: 100 };
    return { ...row, request: '{"messages":[{"role":"user","content":"<img>"}]}', reasoning: 'Plan',
      response: output, tool_calls: '', error: '', truncated: false };
  });

  const settled = () => new Promise(resolve => setImmediate(resolve));
  const poll = async () => { assert.equal(timers.size, 1); [...timers.values()][0](); await settled(); };
  page.setVisible(true);
  await settled();
  assert.deepEqual(requests, ['/api/logs', '/api/logs/one']);
  assert.equal($('request').children.length, 0);
  assert.match($('request').textContent, /<img>/);
  assert.equal($('reasoning').textContent, 'Plan');
  assert.equal($('state').textContent, 'Generating');

  output = 'Hello';
  row.status = 'completed'; row.finish = 'stop'; row.completion_tokens = 8;
  await poll();
  assert.equal($('state').textContent, 'Completed');
  assert.equal($('response').textContent, 'Hello');
  assert.equal($('finish').textContent, 'stop · 8 output tokens');

  denied = true;
  await poll();
  assert.equal($('detail').hidden, true);
  assert.match($('error').textContent, /API key/);
  assert.equal($('key-link').hidden, false);
  assert.equal($('layout').hidden, true);
  denied = false;
  await page.refresh();
  assert.equal($('key-link').hidden, true);
  assert.equal($('layout').hidden, false);
  page.setVisible(false);
  assert.equal(timers.size, 0);
});

test('Monitor lists the latest requests newest first and the state chip follows the server', () => {
  const { root, s, sandbox } = dashboardEnv();
  const fresh = sandbox.SparkDashboard.mount(root);
  const row = (n, finish = 'stop') => ({ at: 1700000000 + n, model: 'MoE', prompt_tokens: 100 * n, cached_tokens: 0, completion_tokens: 10 * n, prefill_ms: 500, decode_ms: 1000, finish });
  s.recent = Array.from({ length: 10 }, (_, n) => row(n + 1));
  fresh.update(s, true, true);
  const rows = root.querySelector('#dash-requests').children;
  assert.equal(rows.length, 8, 'only the latest eight are shown');
  assert.equal(rows[0].children[2].textContent, '1,000 → 100', 'newest request first');
  assert.equal(rows[0].children[3].textContent, '0.50 s');
  assert.equal(rows[0].children[4].textContent, '99.0 tok/s');
  assert.equal(root.querySelector('#dash-requests-empty').hidden, true);
  assert.equal(root.querySelector('#dash-state').className, 'chip warn', 'busy server');
  s.recent = []; s.busy = 0;
  fresh.update(s, true, true);
  assert.equal(root.querySelector('#dash-requests').children.length, 0);
  assert.equal(root.querySelector('#dash-requests-empty').hidden, false);
  fresh.update(null, true, true);
  assert.equal(root.querySelector('#dash-state').className, 'chip bad');
});

// The page's own reply, send, queue and draft code against stand-in elements and a stream the test ends by hand.
function composerEnv() {
  const html = fs.readFileSync(path.join(web, 'index.html'), 'utf8');
  const element = () => ({
    value: '', hidden: false, checked: false, textContent: '', title: '', style: { setProperty() {} }, attrs: {}, children: [],
    scrollHeight: 0, scrollTop: 0, clientHeight: 0, offsetHeight: 0,
    classList: { add() {}, toggle() {} }, setAttribute(k, v) { this.attrs[k] = v; }, focus() {},
    append(...c) { this.children.push(...c); }, replaceChildren(...c) { this.children = c; },
    querySelector: () => null, lastElementChild: { querySelector: () => ({ remove() {}, isConnected: false }) },
  });
  const nodes = new Map(), $ = id => nodes.get(id) || nodes.set(id, element()).get(id);
  $('effort').value = 'low';
  $('effort').options = ['off', 'low', 'high', 'xhigh'].map(value => ({ value, textContent: value }));
  const requests = [];
  const sandbox = {
    $, cur: null, chats: [], busy: null, liveReply: null, nextSystem: '', AbortController, TextDecoder, performance,
    el: () => element(), act: (icon, label, title) => Object.assign(element(), { title: title || label }),
    ResizeObserver: class { observe() {} },
    fetch: async (_, { body, signal }) => {
      let end;
      const chunk = new Promise((resolve, reject) => {
        end = reason => resolve({ done: false, value: new TextEncoder().encode(`data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"${reason}"}]}\n\n`) });
        signal.addEventListener('abort', () => reject(Object.assign(new Error('aborted'), { name: 'AbortError' })));
      });
      requests.push({ body: JSON.parse(body), end });
      let read = false;
      return { ok: true, body: { getReader: () => ({ read: () => read ? Promise.resolve({ done: true }) : (read = true, chunk) }) } };
    },
    thinkingOptions: (effort = $('effort').value) => ({ reasoning_effort: effort }),
    setThinkingEffort: value => { $('effort').value = value; },
    toolset: () => ({ defs: [{ type: 'function', function: { name: 't' } }], by: {} }),
    wire: msgs => msgs.map(m => ({ role: m.role, content: m.content })),
    headers: () => ({}), sampler: () => ({}), save() {}, list() {}, stats() {}, status() {}, chatDetails() {}, body() {}, ic: () => '',
  };
  sandbox.show = () => sandbox.composer();
  vm.createContext(sandbox);
  vm.runInContext(html.slice(html.indexOf('let pendingImages ='), html.indexOf('function addImage(')), sandbox);
  vm.runInContext(html.slice(html.indexOf('async function reply('), html.indexOf("// Models: the server's models folder")), sandbox);
  const flush = () => new Promise(resolve => setImmediate(resolve));
  const key = (name, extra = {}) => $('input').onkeydown({ key: name, preventDefault() {}, ...extra });
  $('form').requestSubmit = () => $('form').onsubmit({ preventDefault() {} });
  const enter = async text => { $('input').value = text; key('Enter'); await flush(); };
  const users = () => [...sandbox.cur.msgs.filter(m => m.role === 'user').map(m => m.content)];   // copied out of the vm's realm
  const queued = () => $('queue').children.map(row => row.children[0].textContent);
  return { sandbox, $, requests, flush, key, enter, users, queued };
}

test('Enter during a reply queues the message with its own reasoning and tools, then sends it', async () => {
  const { $, requests, flush, enter, users, queued, sandbox } = composerEnv();
  await enter('first');
  assert.equal($('halt').hidden, false);
  assert.equal($('send').attrs['aria-label'], 'Add to queue');
  $('effort').value = 'high'; $('tools').checked = true;
  await enter('second');
  $('effort').value = 'off'; $('tools').checked = false;
  assert.equal(requests.length, 1);
  assert.ok(sandbox.busy && !sandbox.busy.signal.aborted, 'the running reply goes on');
  assert.deepEqual(queued(), ['second']);
  assert.equal($('input').value, '');
  requests[0].end('stop'); await flush(); await flush();
  assert.deepEqual(users(), ['first', 'second']);
  assert.equal(requests[1].body.reasoning_effort, 'high');
  assert.equal(requests[1].body.tools.length, 1);
  assert.deepEqual(queued(), []);
});

test('a stopped or cut reply keeps the queue until Send now', async () => {
  for (const stop of [env => env.key('Escape'), env => env.$('halt').onclick(), env => env.requests[0].end('length')]) {
    const env = composerEnv();
    await env.enter('first'); await env.enter('second');
    stop(env); await env.flush(); await env.flush();
    assert.equal(env.requests.length, 1);
    assert.deepEqual(env.queued(), ['second']);
    assert.equal(env.$('halt').hidden, true);
    env.$('queue').children[0].children.find(c => c.title === 'Send now').onclick(); await env.flush();
    assert.deepEqual(env.users(), ['first', 'second']);
    assert.deepEqual(env.queued(), []);
  }
});

test('each chat keeps its own unsent draft', () => {
  const { sandbox, $ } = composerEnv();
  const a = { id: 'a', msgs: [] }, b = { id: 'b', msgs: [] };
  const open = (chat, typed) => { sandbox.cur = chat; sandbox.composer(); if (typed !== undefined) $('input').value = typed; };
  open(a, 'for a'); open(b);
  assert.equal($('input').value, '');
  $('input').value = 'for b';
  open(a); assert.equal($('input').value, 'for a');
  open(null); assert.equal($('input').value, '');
  open(b); assert.equal($('input').value, 'for b');
});
