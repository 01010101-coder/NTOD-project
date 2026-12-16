// Панель what-if / шок-теста вкладки «Город» (change web-kpi-whatif):
// компактная сворачиваемая форма (дождь, зона и множитель шока спроса, режим
// и порог политики) и результат однодневного прогона POST /api/whatif —
// KPI-карточки и таблица по зонам. Стиль и общение с сервером — ванильные,
// как у остальных модулей статики.

(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const els = {};
  let busy = false;

  const formatInt = (value) =>
    typeof value === 'number' && Number.isFinite(value)
      ? Math.round(value).toLocaleString('ru-RU')
      : '—';

  const formatMin = (value) =>
    typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)} мин` : '—';

  const formatShare = (value) =>
    typeof value === 'number' && Number.isFinite(value) ? `${(value * 100).toFixed(1)} %` : '—';

  const formatMillion = (value) =>
    typeof value === 'number' && Number.isFinite(value) ? `${(value / 1e6).toFixed(3)} млн ₽` : '—';

  const setStatus = (text, isError = false) => {
    els.status.textContent = text;
    els.status.classList.toggle('error', isError);
  };

  const setBusy = (value) => {
    busy = value;
    els.run.disabled = value;
    els.run.textContent = value ? 'Считаем…' : 'Запустить 1 день';
  };

  const detailMessage = async (response) => {
    const body = await response.json().catch(() => null);
    const detail = body?.detail;
    if (Array.isArray(detail)) {
      return detail.map((item) => item.msg || JSON.stringify(item)).join('; ');
    }
    return detail || `HTTP ${response.status}`;
  };

  const renderKpis = (data) => {
    const summary = data.summary || {};
    const kpis = [
      ['не обслужено', formatInt(summary.unserved), `отмены ${formatInt(summary.cancelled)}`],
      ['завершено', formatInt(summary.completed), `всего ${formatInt(summary.trips_total)}`],
      ['ожидание', formatMin(summary.avg_wait_min), ''],
      ['доля дефицита', formatShare(summary.deficit_share), ''],
      ['выручка', formatMillion(summary.revenue), ''],
      [
        'политика',
        summary.policy_fire_rate == null ? '—' : formatShare(summary.policy_fire_rate),
        'срабатываний',
      ],
    ];
    els.kpis.innerHTML = '';
    for (const [label, value, sub] of kpis) {
      const item = document.createElement('div');
      item.className = 'wi-kpi';
      const caption = document.createElement('span');
      caption.textContent = label;
      const strong = document.createElement('b');
      strong.className = 'mono';
      strong.textContent = value;
      item.append(caption, strong);
      if (sub) {
        const small = document.createElement('small');
        small.textContent = sub;
        item.appendChild(small);
      }
      els.kpis.appendChild(item);
    }
  };

  const renderZones = (data) => {
    const wrap = els.zones;
    wrap.innerHTML = '';
    const zones = data.zones || [];
    if (!zones.length) return;
    const table = document.createElement('table');
    const thead = document.createElement('thead');
    const headRow = document.createElement('tr');
    for (const title of ['зона', 'заверш.', 'не обслуж.', 'ожид.', 'деф.']) {
      const th = document.createElement('th');
      th.textContent = title;
      headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    const tbody = document.createElement('tbody');
    const shockZone = data.params?.shock_zone;
    for (const zone of zones) {
      const tr = document.createElement('tr');
      if (shockZone != null && zone.zone_id === shockZone) {
        tr.classList.add('wi-shock');
        tr.title = 'зона шока спроса';
      }
      for (const value of [
        zone.name,
        formatInt(zone.completed),
        formatInt(zone.unserved),
        typeof zone.avg_wait_min === 'number' ? zone.avg_wait_min.toFixed(1) : '—',
        typeof zone.deficit_share === 'number' ? `${(zone.deficit_share * 100).toFixed(0)} %` : '—',
      ]) {
        const td = document.createElement('td');
        td.textContent = value;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
    table.append(thead, tbody);
    wrap.appendChild(table);
  };

  const renderResult = (data) => {
    renderKpis(data);
    renderZones(data);
    els.result.classList.remove('hidden');
    const params = data.params || {};
    const parts = [
      `1 день · seed ${data.summary?.seed ?? '—'}`,
      params.rain ? 'дождь' : 'без дождя',
      params.shock_zone == null
        ? 'без шока'
        : `шок зоны ${params.shock_zone} ×${Number(params.shock_mult).toFixed(2)}`,
      `политика ${params.policy_mode} (порог ${Number(params.policy_threshold).toFixed(2)})`,
    ];
    setStatus(parts.join(' · '));
  };

  const collectParams = () => {
    const zoneValue = els.zone.value;
    return {
      rain: els.rain.checked,
      shock_zone: zoneValue === '' ? null : Number(zoneValue),
      shock_mult: Number(els.shock.value),
      policy_mode: els.policy.value,
      policy_threshold: Number(els.threshold.value),
    };
  };

  const onSubmit = async (event) => {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setStatus('прогон 1 дня…');
    els.result.classList.add('hidden');
    try {
      const response = await fetch('/api/whatif', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(collectParams()),
      });
      if (!response.ok) throw new Error(await detailMessage(response));
      renderResult(await response.json());
    } catch (error) {
      setStatus(`what-if не выполнен: ${error.message}`, true);
    } finally {
      setBusy(false);
    }
  };

  const fillZones = async () => {
    try {
      const response = await fetch('/api/city');
      if (!response.ok) return;
      const data = await response.json();
      const zones = data.zones || [];
      els.zone.innerHTML = '';
      const none = document.createElement('option');
      none.value = '';
      none.textContent = 'без шока';
      els.zone.appendChild(none);
      for (const zone of zones) {
        const option = document.createElement('option');
        option.value = String(zone.id);
        option.textContent = `${zone.id} · ${zone.name}`;
        els.zone.appendChild(option);
      }
      const preferred = zones.find((zone) => zone.name === 'center') ?? zones[0];
      els.zone.value = preferred ? String(preferred.id) : '';
    } catch {
      // без списка зон форма работает без шока; повтор не критичен
    }
  };

  const toggle = () => {
    const collapsed = els.root.classList.toggle('collapsed');
    els.toggle.setAttribute('aria-expanded', String(!collapsed));
    const caret = els.toggle.querySelector('.whatif-caret');
    if (caret) caret.textContent = collapsed ? '▸' : '▾';
  };

  const init = () => {
    if (!window.App) return;
    Object.assign(els, {
      root: $('whatif'),
      toggle: $('whatif-toggle'),
      form: $('whatif-form'),
      rain: $('whatif-rain'),
      zone: $('whatif-zone'),
      shock: $('whatif-shock'),
      policy: $('whatif-policy'),
      threshold: $('whatif-threshold'),
      run: $('whatif-run'),
      status: $('whatif-status'),
      result: $('whatif-result'),
      kpis: $('whatif-kpis'),
      zones: $('whatif-zones'),
    });
    if (!els.root || !els.form) return;
    els.toggle.addEventListener('click', toggle);
    els.form.addEventListener('submit', onSubmit);
    fillZones();
  };

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
