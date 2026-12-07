/* Live request history for the server this browser is connected to. */
window.SparkLogs = {
mount(root, load) {
  const $ = id => root.querySelector('#logs-' + id);
  const labels = { queued: 'Queued', reading: 'Reading', generating: 'Generating',
    completed: 'Completed', failed: 'Failed', interrupted: 'Interrupted' };
  const active = state => ['queued', 'reading', 'generating'].includes(state);
  const problem = state => ['failed', 'interrupted'].includes(state);
  const stamp = at => new Date(at).toLocaleString(undefined, { dateStyle: 'short', timeStyle: 'medium' });
  const pretty = value => {
    try { return JSON.stringify(JSON.parse(value), null, 2); } catch { return value; }
  };
  const put = (id, text) => {
    const node = $(id);
    if (node.textContent !== text) node.textContent = text;
  };
  let visible = false, timer, controller, selected, detail, requests = [], lastRows;

  function renderList() {
    const filter = $('filter').value;
    const shown = requests.filter(r => filter === 'all' || (filter === 'active' ? active(r.status) : problem(r.status)));
    if (!shown.some(r => r.id === selected)) selected = shown[0]?.id;
    const signature = JSON.stringify([shown, selected]);
    if (signature === lastRows) return;
    lastRows = signature;
    const focused = document.activeElement?.dataset?.logId;
    const rows = shown.map(request => {
      const row = document.createElement('button');
      row.type = 'button';
      row.className = 'log-row';
      row.dataset.logId = request.id;
      row.setAttribute('aria-pressed', String(request.id === selected));
      const model = document.createElement('span');
      model.className = 'log-model';
      model.textContent = request.model || request.route;
      const time = document.createElement('time');
      time.dateTime = new Date(request.at).toISOString();
      time.textContent = stamp(request.at);
      const state = document.createElement('span');
      state.className = 'log-state';
      state.dataset.state = request.status;
      state.textContent = labels[request.status];
      row.append(model, state, time);
      row.onclick = () => { selected = request.id; renderList(); renderDetail(); refresh(); };
      return row;
    });
    $('rows').replaceChildren(...rows);
    rows.find(row => row.dataset.logId === focused)?.focus({ preventScroll: true });
    $('empty').hidden = shown.length > 0;
    put('empty', filter === 'all' ? 'No requests yet. Send a message from Chat or an API client.' : 'No requests match this filter.');
  }

  function renderDetail() {
    const entry = detail?.id === selected ? detail : null;
    $('detail').hidden = !entry;
    $('placeholder').hidden = !!entry;
    if (!entry) {
      put('placeholder', selected ? 'Loading request…' : 'Select a request to inspect it.');
      return;
    }
    put('model', entry.model || 'Request');
    put('meta', ['POST ' + entry.route, stamp(entry.at), entry.client === 'open' ? 'Open access' : entry.client].join(' · '));
    put('state', labels[entry.status]);
    $('state').dataset.state = entry.status;
    put('finish', entry.finish ? [entry.finish, entry.completion_tokens.toLocaleString() + ' output tokens'].join(' · ') : '');
    put('request', entry.truncated ? entry.request : pretty(entry.request));
    put('reasoning', entry.reasoning || (active(entry.status) ? 'Waiting for reasoning…' : 'No reasoning output.'));
    put('response', entry.response || (active(entry.status) ? 'Waiting for a response…' : 'No text response.'));
    $('tools-section').hidden = !entry.tool_calls;
    put('tools', pretty(entry.tool_calls));
    $('request-error').hidden = !entry.error;
    put('request-error', entry.error);
    $('truncated').hidden = !entry.truncated;
  }

  async function refresh() {
    clearTimeout(timer);
    controller?.abort();
    if (!visible || document.hidden) return;
    const current = new AbortController();
    controller = current;
    const deadline = setTimeout(() => current.abort(), 8000);
    try {
      const data = await load('/api/logs', current.signal);
      if (controller !== current || current.signal.aborted) return;
      requests = data.requests;
      $('error').hidden = true;
      $('key-link').hidden = true;
      $('layout').hidden = false;
      $('retention').hidden = false;
      put('retention', 'Saved on this server · ' + data.history_limit + ' recent requests');
      $('storage').hidden = !data.storage_error;
      renderList();
      renderDetail();
      const request = requests.find(r => r.id === selected);
      if (request && (detail?.id !== selected || detail.status !== request.status || active(request.status))) {
        const entry = await load('/api/logs/' + encodeURIComponent(selected), current.signal);
        if (controller !== current || current.signal.aborted) return;
        detail = entry;
        renderDetail();
      }
    } catch (error) {
      if (controller !== current || current.signal.aborted) return;
      requests = [];
      detail = null;
      renderList();
      renderDetail();
      $('empty').hidden = true;
      $('retention').hidden = true;
      $('storage').hidden = true;
      $('error').hidden = false;
      $('key-link').hidden = !(error.status === 401 || error.type === 'permission_error');
      $('layout').hidden = true;
      put('error', error.message);
    } finally {
      clearTimeout(deadline);
      if (controller === current && visible && !document.hidden) {
        timer = setTimeout(refresh, requests.some(r => active(r.status)) ? 850 : 2200);
      }
    }
  }

  $('filter').onchange = () => { renderList(); renderDetail(); refresh(); };
  document.addEventListener('visibilitychange', refresh);
  return { refresh, setVisible(next) {
    if (visible === next) return;
    visible = next;
    refresh();
  } };
}
};
