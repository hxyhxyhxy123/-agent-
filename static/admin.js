// SuperBiz 商家后台 — B 端
const API = '/api';
const $ = id => document.getElementById(id);
const escape = s => String(s ?? '').replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

const charts = {};
const state = {
  merchant_session: 'mer-' + Math.random().toString(36).slice(2, 10),
  busy: false,
  csr_active: null,           // 当前打开的 CSR 会话 ID
  csr_filter: 'open',
};

const VIEW_META = {
  dashboard: { title: '看板总览', sub: '基于真实订单的核心运营指标' },
  orders:    { title: '订单管理', sub: '搜索/过滤全平台订单' },
  weekly:    { title: '周报中心', sub: 'OpsInsight Agent 自动撰写运营周报（带订单依据）' },
  anomaly:   { title: '异常检测', sub: 'AnomalyDetection Agent 规则层快速排查' },
  csr:       { title: '客服工作台', sub: '人工 + AI 协同回复顾客咨询' },
  knowledge: { title: '知识库', sub: 'RAG 集合管理 (Milvus + SQLite 双模)' },
  assistant: { title: 'AI 运营助手', sub: '自然语言问业务数据' },
};

// ==== 导航 ====
document.querySelectorAll('.nav-item').forEach(a => a.addEventListener('click', e => {
  e.preventDefault();
  const v = a.dataset.view;
  document.querySelectorAll('.nav-item').forEach(x => x.classList.remove('active'));
  a.classList.add('active');
  document.querySelectorAll('.view').forEach(x => x.classList.remove('active'));
  $('view-' + v).classList.add('active');
  $('viewTitle').textContent = VIEW_META[v].title;
  $('viewSubtitle').textContent = VIEW_META[v].sub;
  if (v === 'dashboard') loadDashboard();
  else if (v === 'weekly') loadWeeklyList();
  else if (v === 'anomaly') loadAnomalies();
  else if (v === 'csr') loadCsrList();
  else if (v === 'knowledge') loadCollections();
}));

$('refreshAll').addEventListener('click', () => {
  const active = document.querySelector('.nav-item.active').dataset.view;
  if (active === 'dashboard') loadDashboard();
  else if (active === 'weekly') loadWeeklyList();
  else if (active === 'anomaly') loadAnomalies();
  else if (active === 'csr') loadCsrList();
  else if (active === 'knowledge') loadCollections();
});

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

// ==== 看板 ====
async function loadDashboard() {
  try {
    const data = await api('/merchant/dashboard');
    const ov = data.overview || {};
    $('m-total').textContent = (ov.total_orders ?? 0).toLocaleString();
    $('m-revenue').textContent = '¥' + (ov.total_revenue ?? 0).toLocaleString();
    $('m-avg').textContent = '¥' + (ov.avg_order_value ?? 0).toFixed(2);
    $('m-anomaly').textContent = (data.anomalies || []).length;

    drawLine('trendChart', data.trend_month || [], 'period', ['orders', 'revenue']);
    drawDoughnut('statusChart', ov.by_status || {});

    drawBar('categoryChart', (ov.top_categories || []).slice(0, 8), 'category', 'revenue', '营收 ¥');
    drawBar('brandChart',    (ov.top_brands     || []).slice(0, 8), 'brand', 'orders', '订单数');

    $('paymentBlock').innerHTML = renderTable(data.payment, [
      { key: 'payment_method', label: '支付方式', fmt: v => v || '未填写' },
      { key: 'orders',     label: '订单',   fmt: v => (v||0).toLocaleString() },
      { key: 'revenue',    label: '营收',   fmt: v => '¥' + (v||0).toLocaleString() },
      { key: 'avg_value',  label: '客单价', fmt: v => '¥' + (v||0).toFixed(2) },
    ]);
    $('promotionBlock').innerHTML = renderTable(data.promotion, [
      { key: 'promo',      label: '促销类型', fmt: v => v || '无' },
      { key: 'orders',     label: '订单',   fmt: v => (v||0).toLocaleString() },
      { key: 'revenue',    label: '营收',   fmt: v => '¥' + (v||0).toLocaleString() },
      { key: 'avg_value',  label: '客单价', fmt: v => '¥' + (v||0).toFixed(2) },
    ]);
  } catch (e) {
    alert('看板加载失败：' + e.message);
  }
}

function renderTable(rows, cols) {
  if (!rows || !rows.length) return '<div class="empty-tip">暂无数据</div>';
  return `<table class="data-table"><thead><tr>${
    cols.map(c => `<th>${c.label}</th>`).join('')
  }</tr></thead><tbody>${
    rows.map(r => `<tr>${
      cols.map(c => {
        const raw = r[c.key];
        const val = c.fmt ? c.fmt(raw, r) : escape(raw);
        return `<td>${val}</td>`;
      }).join('')
    }</tr>`).join('')
  }</tbody></table>`;
}

function drawLine(id, data, xKey, yKeys) {
  const ctx = $(id).getContext('2d');
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(ctx, {
    type: 'line',
    data: {
      labels: data.map(d => d[xKey]),
      datasets: yKeys.map((k, i) => ({
        label: k === 'orders' ? '订单数' : '营收',
        data: data.map(d => d[k]),
        borderColor: i === 0 ? '#2563eb' : '#10b981',
        backgroundColor: i === 0 ? 'rgba(37,99,235,0.1)' : 'rgba(16,185,129,0.1)',
        tension: 0.3, yAxisID: i === 0 ? 'y' : 'y1',
      })),
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      scales: {
        y:  { type: 'linear', position: 'left' },
        y1: { type: 'linear', position: 'right', grid: { drawOnChartArea: false } },
      },
    },
  });
}

function drawDoughnut(id, obj) {
  const ctx = $(id).getContext('2d');
  if (charts[id]) charts[id].destroy();
  const labelMap = {
    Pending: '待支付', Paid: '已支付', Shipped: '已发货',
    Delivered: '已送达', Cancelled: '已取消',
  };
  charts[id] = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: Object.keys(obj).map(k => labelMap[k] || k),
      datasets: [{
        data: Object.values(obj),
        backgroundColor: ['#fbbf24', '#60a5fa', '#3b82f6', '#10b981', '#ef4444'],
      }],
    },
    options: { responsive: true, maintainAspectRatio: false },
  });
}

function drawBar(id, data, xKey, yKey, label) {
  const ctx = $(id).getContext('2d');
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.map(d => d[xKey] || '未填写'),
      datasets: [{
        label, data: data.map(d => d[yKey] || 0),
        backgroundColor: '#2563eb',
      }],
    },
    options: {
      responsive: true, maintainAspectRatio: false, indexAxis: 'y',
      plugins: { legend: { display: false } },
    },
  });
}

// ==== 订单管理 ====
$('oSearch').addEventListener('click', loadOrders);
async function loadOrders() {
  const params = new URLSearchParams({
    keyword: $('oKw').value, status: $('oStatus').value,
    category: $('oCat').value, brand: $('oBrand').value, city: $('oCity').value,
    limit: '50',
  });
  $('orderTable').innerHTML = '加载中…';
  try {
    const data = await api('/merchant/orders?' + params);
    if (!data.items.length) {
      $('orderTable').innerHTML = '<div class="empty-tip">未找到匹配订单</div>';
      return;
    }
    $('orderTable').innerHTML = renderTable(data.items, [
      { key: 'order_id', label: '订单号' },
      { key: 'product_name', label: '商品',
        fmt: (v, r) => `${escape(r.brand || '')} ${escape(v || '')}`.trim() || '—' },
      { key: 'category', label: '品类', fmt: v => escape(v || '—') },
      { key: 'amount', label: '金额', fmt: v => '¥' + (v || 0).toFixed(2) },
      { key: 'order_status', label: '状态', fmt: v => statusBadge(v) },
      { key: 'shipping_city', label: '城市', fmt: v => escape(v || '—') },
      { key: 'order_time', label: '下单时间', fmt: v => (v || '').slice(0, 16) },
    ]);
  } catch (e) {
    $('orderTable').innerHTML = '<div class="empty-tip">加载失败：' + escape(e.message) + '</div>';
  }
}

function statusBadge(s) {
  const map = {
    Delivered: ['success', '已送达'], Shipped: ['info', '已发货'],
    Paid: ['info', '已支付'], Pending: ['warn', '待支付'],
    Cancelled: ['danger', '已取消'],
  };
  const [cls, text] = map[s] || ['muted', s || '—'];
  return `<span class="tag ${cls}">${escape(text)}</span>`;
}

// ==== 周报 ====
$('genWeekly').addEventListener('click', async () => {
  $('weeklyOutput').innerHTML = '<span class="muted">OpsInsight Agent 思考中… (约 10-30 秒)</span>';
  $('genWeekly').disabled = true;
  try {
    const r = await fetch(API + '/merchant/weekly-report/generate', { method: 'POST' });
    const data = await r.json();
    $('weeklyOutput').innerHTML = marked.parse(data.answer || '无内容');
  } catch (e) {
    $('weeklyOutput').textContent = '生成失败：' + e.message;
  } finally {
    $('genWeekly').disabled = false;
  }
});

async function loadWeeklyList() {
  try {
    const data = await api('/merchant/weekly-reports?limit=12');
    if (!data.items.length) {
      $('weeklyList').innerHTML = '<div class="empty-tip">暂无周报</div>';
      return;
    }
    $('weeklyList').innerHTML = renderTable(data.items, [
      { key: 'week_start', label: '周期', fmt: (v, r) => `${v} ~ ${r.week_end}` },
      { key: 'total_orders', label: '订单',   fmt: v => (v||0).toLocaleString() },
      { key: 'total_revenue', label: '营收',  fmt: v => '¥' + (v||0).toLocaleString() },
      { key: 'avg_order_value', label: '客单价', fmt: v => '¥' + (v||0).toFixed(2) },
      { key: 'top_category', label: 'TOP 品类', fmt: v => escape(v || '—') },
      { key: 'top_brand', label: 'TOP 品牌',   fmt: v => escape(v || '—') },
      { key: 'delivered_rate', label: '履约率', fmt: v => ((v||0)*100).toFixed(1) + '%' },
      { key: 'cancelled_rate', label: '取消率', fmt: v => ((v||0)*100).toFixed(1) + '%' },
      { key: 'week_start', label: '依据',
        fmt: (v) => `<button class="btn btn-sm" onclick="showWeeklyEvidence('${escape(v)}')">查看订单</button>` },
    ]);
  } catch (e) {
    $('weeklyList').innerHTML = '<div class="empty-tip">加载失败</div>';
  }
}

window.showWeeklyEvidence = async function (weekStart) {
  try {
    const data = await api(`/merchant/weekly-reports/${weekStart}/orders?limit=30`);
    const orders = data.orders || [];
    const html = `
      <div style="margin-top:12px;padding:12px;background:#f8fafc;border-radius:8px;">
        <div style="font-weight:600;margin-bottom:8px;">
          ${weekStart} 周报依据订单（共 ${data.report?.total_orders || 0} 笔，展示前 ${orders.length} 笔）
        </div>
        ${renderTable(orders, [
          { key: 'order_id', label: '订单号' },
          { key: 'product_name', label: '商品', fmt: (v, r) => escape(`${r.brand||''} ${v||''}`.trim()) },
          { key: 'category', label: '品类', fmt: v => escape(v || '—') },
          { key: 'amount', label: '金额', fmt: v => '¥' + (v || 0).toFixed(2) },
          { key: 'order_status', label: '状态', fmt: v => statusBadge(v) },
          { key: 'shipping_city', label: '城市', fmt: v => escape(v || '—') },
          { key: 'order_time', label: '时间', fmt: v => (v || '').slice(0, 16) },
        ])}
      </div>`;
    let panel = document.getElementById('weeklyEvidencePanel');
    if (!panel) {
      panel = document.createElement('div');
      panel.id = 'weeklyEvidencePanel';
      $('view-weekly').appendChild(panel);
    }
    panel.innerHTML = html;
  } catch (e) {
    alert('获取依据失败：' + e.message);
  }
};

// ==== 异常检测 ====
async function loadAnomalies() {
  try {
    const data = await api('/merchant/anomalies');
    if (!data.items.length) {
      $('anomalyList').innerHTML = '<div class="empty-tip">未检测到异常</div>';
      return;
    }
    $('anomalyList').innerHTML = data.items.map(a => `
      <div class="anomaly-item ${escape(a.level)}">
        <div class="anomaly-title">
          <span class="tag ${a.level==='high'?'danger':a.level==='medium'?'warn':'muted'}">${escape(a.level)}</span>
          ${escape(a.title)}
        </div>
        <div class="anomaly-detail">${escape(a.detail)}</div>
        <div class="anomaly-suggestion">建议：${escape(a.suggestion)}</div>
      </div>
    `).join('');
  } catch (e) {
    $('anomalyList').innerHTML = '<div class="empty-tip">加载失败</div>';
  }
}

// ==== 客服工作台 ====
$('csrFilter').addEventListener('change', e => {
  state.csr_filter = e.target.value;
  loadCsrList();
});

async function loadCsrList() {
  $('csrConvList').innerHTML = '加载中…';
  try {
    const params = new URLSearchParams({ status: state.csr_filter, limit: '50' });
    const data = await api('/csr/conversations?' + params);
    if (!data.items.length) {
      $('csrConvList').innerHTML = '<div class="empty-tip">暂无会话</div>';
      return;
    }
    $('csrConvList').innerHTML = data.items.map(c => `
      <div class="csr-conv-item ${state.csr_active===c.conv_id?'active':''}"
           onclick="openCsrConv('${c.conv_id}')">
        <div class="csr-conv-head">
          <span class="csr-name">${escape(c.customer_name || c.customer_id)}</span>
          ${c.unread_from_customer ? '<span class="tag danger">未回复</span>' : ''}
          ${c.priority==='high' ? '<span class="tag warn">高优</span>' : ''}
        </div>
        <div class="csr-conv-topic">${escape(c.topic || '一般咨询')}</div>
        <div class="csr-conv-preview">
          <span class="muted small">${escape((c.last_sender==='customer'?'顾客：':c.last_sender==='csr'?'我：':'AI：'))}</span>
          ${escape(c.last_content || '（暂无消息）')}
        </div>
        <div class="csr-conv-time muted small">${escape((c.last_active||'').slice(5, 16))}</div>
      </div>
    `).join('');
  } catch (e) {
    $('csrConvList').innerHTML = '<div class="empty-tip">加载失败</div>';
  }
}

window.openCsrConv = async function (convId) {
  state.csr_active = convId;
  document.querySelectorAll('.csr-conv-item').forEach(el =>
    el.classList.toggle('active', el.getAttribute('onclick')?.includes(convId)));
  $('csrInput').disabled = false;
  $('csrSendBtn').disabled = false;
  $('csrDraftBtn').disabled = false;
  $('csrCloseBtn').disabled = false;
  $('csrMessages').innerHTML = '加载中…';
  try {
    const data = await api(`/csr/conversations/${convId}`);
    const conv = data.conversation;
    $('csrTitle').textContent = `${conv.customer_name || conv.customer_id} · ${conv.topic || '咨询'}`;
    renderCsrMessages(data.messages || []);
  } catch (e) {
    $('csrMessages').innerHTML = '<div class="empty-tip">加载失败：' + escape(e.message) + '</div>';
  }
};

function renderCsrMessages(msgs) {
  if (!msgs.length) {
    $('csrMessages').innerHTML = '<div class="empty-tip">暂无消息</div>';
    return;
  }
  $('csrMessages').innerHTML = msgs.map(m => {
    const cls = m.sender === 'customer' ? 'from-customer'
              : m.sender === 'ai' ? 'from-ai' : 'from-csr';
    const label = m.sender === 'customer' ? '顾客'
                : m.sender === 'ai' ? 'AI 草稿' : '客服';
    const ai = m.ai_assisted ? ' <span class="tag info">AI 协助</span>' : '';
    return `
      <div class="csr-msg ${cls}">
        <div class="csr-msg-head"><b>${label}</b>${ai}<span class="muted small"> · ${escape((m.created_at||'').slice(5, 16))}</span></div>
        <div class="csr-msg-body">${escape(m.content || '').replace(/\n/g, '<br>')}</div>
      </div>`;
  }).join('');
  const box = $('csrMessages');
  box.scrollTop = box.scrollHeight;
}

$('csrSendBtn').addEventListener('click', async () => {
  if (!state.csr_active) return;
  const text = $('csrInput').value.trim();
  if (!text) return;
  $('csrSendBtn').disabled = true;
  try {
    const aiAssisted = $('csrInput').dataset.fromAi === '1';
    await fetch(API + `/csr/conversations/${state.csr_active}/reply`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ content: text, ai_assisted: aiAssisted }),
    });
    $('csrInput').value = '';
    $('csrInput').dataset.fromAi = '0';
    await openCsrConv(state.csr_active);
    loadCsrList();
  } catch (e) {
    alert('发送失败：' + e.message);
  } finally {
    $('csrSendBtn').disabled = false;
  }
});

$('csrDraftBtn').addEventListener('click', async () => {
  if (!state.csr_active) return;
  $('csrDraftBtn').disabled = true;
  $('csrDraftBtn').textContent = 'AI 起草中…';
  try {
    const r = await fetch(API + `/csr/conversations/${state.csr_active}/draft`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    const data = await r.json();
    $('csrInput').value = data.draft || '';
    $('csrInput').dataset.fromAi = '1';
    $('csrInput').focus();
  } catch (e) {
    alert('AI 起草失败：' + e.message);
  } finally {
    $('csrDraftBtn').disabled = false;
    $('csrDraftBtn').textContent = 'AI 起草';
  }
});

$('csrCloseBtn').addEventListener('click', async () => {
  if (!state.csr_active) return;
  if (!confirm('确认关闭这个会话？')) return;
  await fetch(API + `/csr/conversations/${state.csr_active}/status`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ status: 'closed' }),
  });
  loadCsrList();
});

// ==== 知识库 ====
async function loadCollections() {
  try {
    const data = await api('/knowledge/collections');
    $('kbCollections').innerHTML = data.items.map(c => `
      <div class="kb-collection-card">
        <div>
          <div style="font-weight:600;">${escape(c.name)}</div>
          <div class="muted small">${escape(c.description)}</div>
        </div>
        <div>
          <span class="tag">${c.doc_count} 条</span>
          <span class="tag ${c.milvus_ready?'success':'muted'}">${c.milvus_ready?'Milvus':'SQLite'}</span>
        </div>
      </div>
    `).join('');
  } catch (e) {
    $('kbCollections').innerHTML = '<div class="empty-tip">加载失败</div>';
  }
}

$('kbFile').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append('file', file);
  fd.append('collection', 'customer_service_manual');
  const r = await fetch(API + '/knowledge/upload', { method: 'POST', body: fd });
  const data = await r.json();
  alert(data.ok ? `已索引 ${data.chunks} 段文本` : '上传失败');
  loadCollections();
});

$('kbSearch').addEventListener('click', async () => {
  const col = $('kbCol').value;
  const q = $('kbQuery').value.trim();
  if (!q) return;
  $('kbResults').innerHTML = '检索中…';
  try {
    const params = new URLSearchParams({ collection: col, query: q, top_k: '5' });
    const r = await fetch(API + '/knowledge/search?' + params, { method: 'POST' });
    const data = await r.json();
    if (!data.items.length) {
      const size = data.collection_size ?? 0;
      const tip = size === 0
        ? `当前集合「${escape(col)}」尚无文档，请先上传或换一个集合（如客服手册）。`
        : `集合共 ${size} 条文档，但没有匹配「${escape(q)}」的内容。换个关键词试试？`;
      $('kbResults').innerHTML = `<div class="empty-tip">${tip}</div>`;
      return;
    }
    $('kbResults').innerHTML = data.items.map((h, i) =>
      `<div><b>[${i + 1}] score=${(h.score || 0).toFixed(2)}</b><br>${escape(h.content)}</div>`
    ).join('');
  } catch (e) {
    $('kbResults').innerHTML = '检索失败';
  }
});

// ==== AI 运营助手 ====
$('merchantSend').addEventListener('click', merchantChat);
$('merchantClear').addEventListener('click', () => {
  state.merchant_session = 'mer-' + Math.random().toString(36).slice(2, 10);
  $('merchantChatBody').innerHTML = '';
});
$('merchantInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); merchantChat(); }
});

async function merchantChat() {
  if (state.busy) return;
  const text = $('merchantInput').value.trim();
  if (!text) return;
  state.busy = true;
  $('merchantInput').value = '';

  const body = $('merchantChatBody');
  body.insertAdjacentHTML('beforeend', `<div class="msg-bubble user">${escape(text)}</div>`);

  const traceWrap = document.createElement('div');
  traceWrap.className = 'agent-trace';
  traceWrap.innerHTML = '<div><b>Agent 推理过程</b></div><div class="trace-body"></div>';
  body.appendChild(traceWrap);

  const aiBubble = document.createElement('div');
  aiBubble.className = 'msg-bubble ai';
  aiBubble.innerHTML = '<span class="muted small">处理中…</span>';
  body.appendChild(aiBubble);

  body.scrollTop = body.scrollHeight;
  const traceBody = traceWrap.querySelector('.trace-body');

  try {
    const res = await fetch(API + '/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: state.merchant_session, query: text, role: 'merchant',
      }),
    });
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let answer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      // sse-starlette 用 \r\n\r\n 作分隔，必须兼容 CRLF。
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || '';
      for (const block of blocks) {
        const data = block.split(/\r?\n/).filter(l => l.startsWith('data:'))
          .map(l => l.replace(/^data:\s?/, '')).join('\n');
        if (!data) continue;
        try {
          const ev = JSON.parse(data);
          handleMerchantEvent(ev, traceBody, aiBubble);
          if (ev.type === 'answer') answer = ev.content;
        } catch (_) {}
      }
    }
    if (!answer) aiBubble.innerHTML = '<span class="muted small">无回复</span>';
  } catch (e) {
    aiBubble.innerHTML = `<span style="color:var(--danger)">出错：${escape(e.message)}</span>`;
  } finally {
    state.busy = false;
    body.scrollTop = body.scrollHeight;
  }
}

function handleMerchantEvent(ev, traceBody, aiBubble) {
  const t = ev.type;
  let line = null;
  if      (t === 'router')         line = `🧭 路由：<b>${escape(ev.intent)}</b> · ${escape(ev.reasoning || '')}`;
  else if (t === 'agent_start')    line = `▶ ${escape(ev.agent)} 启动`;
  else if (t === 'tool_call')      line = `→ 调用 <code>${escape(ev.tool)}</code>`;
  else if (t === 'tool_result')    line = `✓ 返回：${escape((ev.preview || '').slice(0, 100))}`;
  else if (t === 'thought')        line = `💭 ${escape(ev.content || '')}`;
  else if (t === 'agent_call')     line = `🤝 委托 <b>${escape(ev.target)}</b>：${escape((ev.query || '').slice(0, 80))}`;
  else if (t === 'agent_response') line = `↩ ${escape(ev.target)} 返回：${escape((ev.preview || '').slice(0, 80))}`;

  if (line) {
    const div = document.createElement('div');
    div.className = 'trace-line';
    div.innerHTML = line;
    traceBody.appendChild(div);
  }

  if (t === 'answer') {
    aiBubble.innerHTML = marked.parse(ev.content || '');
  } else if (t === 'error') {
    aiBubble.innerHTML = `<span style="color:var(--danger)">${escape(ev.message || '')}</span>`;
  }
}

// ==== Boot ====
async function checkHealth() {
  try {
    const r = await fetch('/health');
    const d = await r.json();
    $('apiStatus').textContent = `${d.status} · ${(d.data || {}).total_orders || 0} 单`;
  } catch (e) {
    $('apiStatus').textContent = 'API 异常';
  }
}
checkHealth();
loadDashboard();
