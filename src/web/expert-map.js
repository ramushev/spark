/* Dashboard expert map. Each square is one real (layer, expert) pair. */
(() => {
  const node = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  };
  const state = (resident, active, ram) => active === '1' ? 'active' : resident === '1' ? 'cached' : ram === '1' ? 'ram' : '';
  function mount(root) {
    root.classList.add('expert-view');
    const counts = node('div', 'expert-counts'), values = [];
    for (const [cls, label] of [['', 'Total experts'], ['cached', 'Cached in VRAM'], ['ram', 'Cached in RAM'], ['active', 'Routed recently']]) {
      const box = node('div', cls), value = node('strong', '', '–');
      box.append(value, node('span', '', label)); counts.append(box); values.push(value);
    }
    const toolbar = node('div', 'expert-toolbar'), geometry = node('span'), routing = node('span');
    toolbar.append(geometry, routing);
    const matrix = node('div', 'expert-matrix'), axis = node('div', 'expert-axis'), ranges = node('span');
    axis.append(node('span', '', 'Layer'), ranges);
    const grid = node('div', 'expert-grid'), key = node('div', 'expert-key');
    matrix.append(axis, grid);
    for (const [cls, label] of [['', 'Partial / unconfirmed'], ['cached', 'VRAM'], ['ram', 'RAM'], ['active', 'Recently active']]) {
      const item = node('span', cls); item.append(node('i'), document.createTextNode(label)); key.append(item);
    }
    const empty = node('div', 'expert-empty');
    root.replaceChildren(counts, toolbar, matrix, key, empty);
    const inspection = node('div', 'expert-inspection');
    inspection.hidden = true; inspection.setAttribute('role', 'status'); inspection.setAttribute('aria-live', 'polite');
    root.append(inspection);
    let topology = '', data = null, groups = [], frame = null, focused = null, palette = '';
    const colors = () => {
      const style = getComputedStyle(root);
      return ['--expert-off', '--expert-cache', '--expert-ram', '--expert-active', '--ink'].map(k => style.getPropertyValue(k).trim());
    };
    const layerName = l => `${l.draft ? 'Draft · ' : ''}Layer ${l.layer}`;
    function describe(group) {
      const l = data.layers[group.index], e = group.selected;
      if (e == null) return '';
      const ram = l.ram?.[e] === '1' ? 'Cached in RAM' : l.ram?.[e] === '0' ? 'Not fully resident in RAM' : 'RAM residency unconfirmed';
      return `${layerName(l)} · Expert ${e} · ${l.resident[e] === '1' ? 'Cached in VRAM' : 'Outside the VRAM cache'} · ${ram}${l.active[e] === '1' ? ' · Recently routed' : ''}`;
    }
    function inspect() {
      inspection.hidden = !focused || focused.selected == null;
      if (!inspection.hidden) {
        const text = describe(focused);
        if (inspection.textContent !== text) inspection.textContent = text;
      }
    }
    function schedule() {
      if (frame != null) return;
      frame = requestAnimationFrame(() => { frame = null; paint(); });
    }
    function layout() {
      // Use the actual component width, including when Dashboard becomes visible again.
      if (!data || !matrix.clientWidth) return;
      const width = Math.max(1, matrix.clientWidth - 48), dpr = Math.max(1, window.devicePixelRatio || 1);
      const pixels = Math.max(1, Math.round(width * dpr)), gap = Math.max(1, Math.round(dpr));
      const capacity = Math.max(1, Math.floor((width + 1) / 5));
      for (const group of groups) {
        if (group.width === pixels && group.dpr === dpr) continue;
        const n = data.layers[group.index].resident.length, count = Math.ceil(n / capacity);
        const base = count ? Math.floor(n / count) : 0, extra = n - base * count;
        group.rows = []; group.rects = new Int32Array(n * 4);
        let start = 0, top = 0;
        for (let r = 0; r < count; r++) {
          const columns = base + (r < extra ? 1 : 0);
          const height = Math.max(1, Math.round((pixels - (columns - 1) * gap) / Math.max(1, columns)));
          group.rows.push({ start, count: columns });
          for (let c = 0; c < columns; c++) {
            const left = Math.round(c * (pixels + gap) / columns);
            const right = Math.round((c + 1) * (pixels + gap) / columns) - gap;
            group.rects.set([left, top, Math.max(1, right - left), height], (start + c) * 4);
          }
          start += columns; top += height + gap;
        }
        group.width = pixels; group.dpr = dpr; group.force = true;
        group.canvas.width = pixels; group.canvas.height = Math.max(1, top - gap);
        group.canvas.style.height = `${group.canvas.height / dpr}px`;
      }
      const maxExperts = Math.max(1, ...data.layers.map(l => l.resident.length));
      const minRows = Math.min(...groups.map(g => g.rows.length)), maxRows = Math.max(...groups.map(g => g.rows.length));
      const rowLabel = minRows === maxRows ? maxRows : `${minRows}–${maxRows}`;
      ranges.textContent = `Expert IDs 0–${maxExperts - 1}${maxRows > 1 ? ` · ${rowLabel} rows per layer` : ''}`;
      schedule();
    }
    function build() {
      focused = null; inspection.hidden = true; groups = [];
      grid.replaceChildren(...data.layers.map((l, index) => {
        const layer = node('div', 'expert-layer');
        const title = node('span', 'expert-layer-id', `${l.draft ? 'D·' : ''}${String(l.layer).padStart(2, '0')}`);
        const canvas = node('canvas', 'expert-canvas');
        canvas.setAttribute('role', 'img'); canvas.setAttribute('tabindex', '0');
        // Text fallback and the accessible summary remain available if Canvas 2D is unsupported.
        canvas.textContent = `${layerName(l)}: ${l.resident.length} experts.`;
        const group = { index, canvas, ctx: canvas.getContext('2d'), rows: [], rects: null,
          codes: new Uint8Array(l.resident.length).fill(255), selected: null, paintedSelection: null, force: true, last: null };
        groups.push(group);
        canvas.addEventListener('focus', () => { focused = group; group.selected = data.layers[index].resident.length ? 0 : null; inspect(); schedule(); });
        canvas.addEventListener('blur', () => { group.selected = null; if (focused === group) focused = null; inspect(); schedule(); });
        canvas.addEventListener('keydown', e => {
          if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Home', 'End', 'Escape'].includes(e.key)) return;
          e.preventDefault();
          const n = data.layers[index].resident.length;
          if (!n) return;
          let selected = group.selected ?? 0;
          if (e.key === 'Escape') group.selected = null;
          else {
            if (e.key === 'Home') selected = 0;
            else if (e.key === 'End') selected = n - 1;
            else if (e.key === 'ArrowLeft') selected--;
            else if (e.key === 'ArrowRight') selected++;
            else {
              const r = group.rows.findIndex(row => selected >= row.start && selected < row.start + row.count);
              const next = group.rows[r + (e.key === 'ArrowUp' ? -1 : 1)];
              if (next) selected = next.start + Math.min(selected - group.rows[r].start, next.count - 1);
            }
            group.selected = Math.max(0, Math.min(n - 1, selected));
          }
          focused = group; inspect(); schedule();
        });
        layer.append(title, canvas); return layer;
      }));
    }
    function summarize() {
      for (const group of groups) {
        const l = data.layers[group.index];
        if (group.summaryResident === l.resident && group.summaryRam === l.ram && group.summaryActive === l.active) continue;
        let cached = 0, ram = 0, active = 0;
        for (let e = 0; e < l.resident.length; e++) {
          if (l.resident[e] === '1') cached++;
          else if (l.ram?.[e] === '1') ram++;
          if (l.active[e] === '1') active++;
        }
        group.canvas.setAttribute('aria-label', `${layerName(l)}: ${l.resident.length} experts, ${cached} cached in VRAM, ${ram} confirmed in RAM outside VRAM, ${active} recently routed. Use arrow keys to inspect experts, Home or End to jump, and Escape to clear inspection.`);
        group.summaryResident = l.resident; group.summaryRam = l.ram; group.summaryActive = l.active;
      }
      inspect();
    }
    function paint() {
      if (!data || !matrix.clientWidth) return;
      const ink = colors(), nextPalette = ink.join('|'), recolor = nextPalette !== palette;
      palette = nextPalette;
      for (const group of groups) {
        const { canvas, ctx, rects, codes } = group;
        if (!ctx || !rects) continue;
        const l = data.layers[group.index], last = group.last;
        const full = group.force || recolor;
        const changed = !last || last.resident !== l.resident || last.ram !== l.ram || last.active !== l.active;
        const selectionChanged = group.paintedSelection !== group.selected;
        if (!full && !changed && !selectionChanged) continue;
        const draw = (e, code) => {
          ctx.fillStyle = ink[code];
          ctx.fillRect(rects[e * 4], rects[e * 4 + 1], rects[e * 4 + 2], rects[e * 4 + 3]);
        };
        if (full) ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (full || changed) for (let e = 0; e < l.resident.length; e++) {
          const code = l.active[e] === '1' ? 3 : l.resident[e] === '1' ? 1 : l.ram?.[e] === '1' ? 2 : 0;
          if (full || codes[e] !== code) draw(e, code);
          codes[e] = code;
        }
        // Restore the previous selection before outlining the keyboard-selected expert.
        if (selectionChanged && group.paintedSelection != null) draw(group.paintedSelection, codes[group.paintedSelection]);
        if (group.selected != null) {
          const e = group.selected, line = Math.max(1, Math.round(group.dpr));
          ctx.strokeStyle = ink[4]; ctx.lineWidth = line;
          ctx.strokeRect(rects[e * 4] + line / 2, rects[e * 4 + 1] + line / 2,
            Math.max(0, rects[e * 4 + 2] - line), Math.max(0, rects[e * 4 + 3] - line));
        }
        group.paintedSelection = group.selected; group.force = false;
        group.last = { resident: l.resident, ram: l.ram, active: l.active };
      }
    }
    new ResizeObserver(layout).observe(matrix);
    return {
      update(s) {
        const map = s?.expert_map;
        const available = !!map?.layers?.length && !s.loading && !s.unloaded;
        for (const e of [counts, toolbar, matrix, key]) e.hidden = !available;
        empty.hidden = available;
        if (!available) {
          empty.textContent = !s ? 'Server offline. Expert activity will return when the connection is restored.'
            : s.loading ? 'Loading model… Expert residency appears after loading.'
            : !s.model || s.unloaded ? 'Load a mixture-of-experts model to see its expert map.'
            : s.expert_total > 0 ? 'Per-expert telemetry is not available for this model backend.'
            : 'This is a dense model. It uses its weights directly, with no routed experts.';
          values.forEach(v => { v.textContent = '–'; });
          if (frame != null) { cancelAnimationFrame(frame); frame = null; }
          grid.replaceChildren(); groups = []; topology = ''; data = null; focused = null; inspection.hidden = true;
          return;
        }
        data = map;
        const outside = map.total - map.cached, unknown = map.ram_unknown || 0;
        const ram = typeof map.cached_ram !== 'number' || (outside > 0 && unknown === outside) ? '–'
          : map.cached_ram.toLocaleString();
        [map.total, map.cached, ram, map.active].forEach((n, i) => { values[i].textContent = n.toLocaleString(); });
        const sizes = new Set(map.layers.map(l => l.resident.length));
        geometry.textContent = `${map.layers.length} layer${map.layers.length === 1 ? '' : 's'}${sizes.size === 1 ? ` × ${map.layers[0].resident.length}` : ` · ${map.total.toLocaleString()}`} experts`;
        routing.textContent = `All layers · top-${map.top_k} per layer`;
        const nextTopology = `${s.model}|${map.layers.map(l => `${l.layer}:${+l.draft}:${l.resident.length}`).join(',')}`;
        if (topology !== nextTopology) {
          topology = nextTopology;
          build();
        }
        summarize(); layout();
      },
    };
  }
  window.SparkExperts = { mount, state };
})();
