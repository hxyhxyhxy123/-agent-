// SuperBiz 顾客端 (C 端) — 多 Agent 思考链展示版

const API = '/api';
const $ = id => document.getElementById(id);
const escape = s => String(s ?? '').replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

const state = {
  users: [],
  user_id: null,
  orders: [],
  selectedOrder: null,
  session_id: 'cust-' + Math.random().toString(36).slice(2, 10),
  busy: false,
};

// ==== Agent 中文标签 & 图标 ====
const AGENT_INFO = {
  router: { name: '路由 Agent', icon: '🧭', color: 'router' },
  order_service: { name: '订单查询 Agent', icon: '📦', color: 'start' },
  after_sales: { name: '售后处理 Agent', icon: '🛠', color: 'start' },
  recommend: { name: '推荐主控', icon: '✨', color: 'start' },
  understand: { name: 'Understand Agent', icon: '🧠', color: 'thought' },
  generate: { name: 'Generate Agent', icon: '💡', color: 'tool' },
  data_analysis: { name: '数据分析 Agent', icon: '📊', color: 'start' },
  ops_insight: { name: '运营洞察 Agent', icon: '📈', color: 'start' },
  anomaly: { name: '异常检测 Agent', icon: '⚠️', color: 'start' },
  chitchat: { name: '对话 Agent', icon: '💬', color: 'start' },
};

const STATUS_LABEL = {
  Pending: '待支付', Paid: '已支付', Shipped: '已发货',
  Delivered: '已送达', Cancelled: '已取消',
};
const STATUS_TAG = {
  Delivered: 'success', Shipped: 'primary',
  Paid: 'warn', Pending: 'warn', Cancelled: 'danger',
};

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

// ==== 1. 用户身份 ====
async function loadUsers() {
  const data = await api('/customer/users');
  state.users = data.items;
  $('userPicker').innerHTML = data.items.map(u =>
    `<option value="${u.user_id}">${escape(u.name)} (${u.user_id}) · ${escape(u.tag)} · ${u.total_orders}单</option>`
  ).join('');
  if (data.items.length) await switchUser(data.items[0].user_id);
}
$('userPicker').addEventListener('change', e => switchUser(e.target.value));

async function switchUser(uid) {
  state.user_id = uid;
  state.selectedOrder = null;
  await Promise.all([loadOrders(), loadRecommendations()]);
  refreshSuggestions();
}

// ==== 2. 订单列表 ====
$('refreshOrders').addEventListener('click', loadOrders);

async function loadOrders() {
  if (!state.user_id) return;
  $('orderList').innerHTML = '<div class="empty-tip">载入中…</div>';
  try {
    const data = await api(`/customer/${state.user_id}/orders?limit=20`);
    state.orders = data.items;
    if (!data.items.length) {
      $('orderList').innerHTML = '<div class="empty-tip">暂无订单</div>';
      return;
    }
    $('orderList').innerHTML = data.items.map(o => `
      <div class="order-row" data-id="${o.order_id}">
        <div class="o-line1">
          <span>${o.order_id}</span>
          <span>¥${o.amount.toFixed(2)}</span>
        </div>
        <div class="o-name">${escape(o.brand || '')} ${escape(o.product_name)}</div>
        <div class="o-meta">
          <span class="tag ${STATUS_TAG[o.order_status] || 'muted'}">${STATUS_LABEL[o.order_status] || o.order_status}</span>
          <span>${escape(o.shipping_city || '')}</span>
          <span>${(o.order_time || '').slice(0, 10)}</span>
        </div>
      </div>
    `).join('');
    document.querySelectorAll('.order-row').forEach(el => {
      el.addEventListener('click', () => {
        document.querySelectorAll('.order-row').forEach(r => r.classList.remove('active'));
        el.classList.add('active');
        state.selectedOrder = el.dataset.id;
        $('chatInput').value = `查一下订单 ${el.dataset.id} 的详情`;
        $('chatInput').focus();
      });
    });
  } catch (e) {
    $('orderList').innerHTML = `<div class="empty-tip">载入失败：${e.message}</div>`;
  }
}

// ==== 3. 推荐商品（首页触发 DualAgent-Rec） ====
async function loadRecommendations() {
  if (!state.user_id) return;
  $('recList').innerHTML = '<div class="empty-tip">Understand Agent + Generate Agent 分析中…</div>';
  try {
    const r = await fetch(API + `/customer/${state.user_id}/recommend?query=${encodeURIComponent('根据我的历史订单推荐商品')}`, {
      method: 'POST'
    });
    const data = await r.json();
    const recs = data.recommendations || [];
    if (!recs.length) {
      $('recList').innerHTML = '<div class="empty-tip">暂无推荐</div>';
      return;
    }
    $('recList').innerHTML = recs.slice(0, 5).map(r => `
      <div class="rec-row">
        <div class="rec-cat">${escape(r.category || '')}</div>
        <div class="rec-name">${escape(r.brand || '')} ${escape(r.product_name)}</div>
        <div class="rec-reason">${escape(r.reason || '')}</div>
      </div>
    `).join('');
    $('recHint').textContent = `偏好：${(data.preferences && data.preferences.summary) || '分析中'}`;
  } catch (e) {
    $('recList').innerHTML = `<div class="empty-tip">推荐载入失败：${e.message}</div>`;
  }
}

// ==== 4. 聊天（核心：Agent trace 展示） ====
$('chatSend').addEventListener('click', sendChat);
$('chatClear').addEventListener('click', clearChat);
$('chatInput').addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
    e.preventDefault();
    sendChat();
  }
});

function refreshSuggestions() {
  const sugs = state.selectedOrder
    ? [`查一下订单 ${state.selectedOrder}`, '物流为什么还没更新', '能申请退款吗']
    : ['推荐点美妆给我', '我想买个手机', '我的最近订单'];
  $('chatSuggest').innerHTML = sugs.map(q =>
    `<span class="chip" data-q="${escape(q)}">${escape(q)}</span>`
  ).join('');
  document.querySelectorAll('.chip').forEach(c =>
    c.addEventListener('click', () => { $('chatInput').value = c.dataset.q; sendChat(); })
  );
}

function clearChat() {
  state.session_id = 'cust-' + Math.random().toString(36).slice(2, 10);
  $('chatBody').innerHTML = `
    <div class="msg msg-assistant">
      <div class="msg-avatar">AI</div>
      <div class="msg-bubble">会话已清空，请问需要帮忙什么？</div>
    </div>`;
  fetch(API + '/chat/clear', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({session_id: state.session_id})
  }).catch(() => {});
}

function appendUserMsg(text) {
  const div = document.createElement('div');
  div.className = 'msg msg-user';
  div.innerHTML = `<div class="msg-avatar">您</div><div class="msg-bubble">${escape(text)}</div>`;
  $('chatBody').appendChild(div);
  scrollToBottom();
}

function appendAssistantMsg() {
  const wrap = document.createElement('div');
  wrap.className = 'msg msg-assistant';
  wrap.innerHTML = `
    <div class="msg-avatar">AI</div>
    <div class="msg-content" style="flex:1; max-width:85%;">
      <div class="agent-trace" style="display:none;">
        <div class="agent-trace-head">
          <span class="agent-trace-title">Agent 思考链</span>
          <span class="agent-trace-toggle">▾ 点击收起</span>
        </div>
        <div class="agent-trace-body"></div>
      </div>
      <div class="msg-bubble"><span class="muted small">处理中…</span></div>
    </div>`;
  $('chatBody').appendChild(wrap);

  const trace = wrap.querySelector('.agent-trace');
  const traceHead = wrap.querySelector('.agent-trace-head');
  const traceBody = wrap.querySelector('.agent-trace-body');
  const bubble = wrap.querySelector('.msg-bubble');

  traceHead.addEventListener('click', () => {
    trace.classList.toggle('collapsed');
    traceHead.querySelector('.agent-trace-toggle').textContent =
      trace.classList.contains('collapsed') ? '▸ 点击展开' : '▾ 点击收起';
  });

  return { wrap, trace, traceBody, bubble };
}

function appendTraceLine(traceBody, type, agent, content) {
  const info = AGENT_INFO[agent] || { name: agent, icon: '·', color: 'result' };
  const div = document.createElement('div');
  div.className = 'trace-line';
  let icon = info.icon;
  let label = info.name;
  if (type === 'tool_call') { icon = '→'; label = `${info.name} 调用`; }
  else if (type === 'tool_result') { icon = '✓'; label = `${info.name} 返回`; }
  else if (type === 'thought') { icon = '💭'; label = info.name; }
  else if (type === 'agent_start') { icon = '▶'; label = `${info.name} 启动`; }
  else if (type === 'router') { icon = '🧭'; label = '路由判定'; }

  div.innerHTML = `
    <span class="trace-icon ${info.color}">${icon}</span>
    <span class="trace-content"><b>${escape(label)}</b>: ${content}</span>`;
  traceBody.appendChild(div);
}

function scrollToBottom() {
  $('chatBody').scrollTop = $('chatBody').scrollHeight;
}

async function sendChat() {
  if (state.busy) return;
  const text = $('chatInput').value.trim();
  if (!text) return;
  state.busy = true;
  appendUserMsg(text);
  $('chatInput').value = '';

  const role = 'customer';
  const { trace, traceBody, bubble } = appendAssistantMsg();
  trace.style.display = 'block';

  let answerBuf = '';

  try {
    const res = await fetch(API + '/chat/stream', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        session_id: state.session_id, query: text, role,
        user_id: state.user_id,
      }),
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      // sse-starlette 输出的分隔符是 \r\n\r\n，旧代码用 '\n\n' 切割切不出来，
      // 导致整个流积在 buffer 里、永远拿不到 answer。
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || '';
      for (const block of blocks) {
        const data = block.split(/\r?\n/).filter(l => l.startsWith('data:'))
          .map(l => l.replace(/^data:\s?/, '')).join('\n');
        if (!data) continue;
        try {
          const ev = JSON.parse(data);
          handleEvent(ev);
        } catch (_) {}
      }
    }
    if (!answerBuf) bubble.innerHTML = '<span class="muted small">（未收到回复内容）</span>';
  } catch (e) {
    bubble.innerHTML = `<span style="color:var(--danger)">错误：${escape(e.message)}</span>`;
  } finally {
    state.busy = false;
  }

  function handleEvent(ev) {
    const t = ev.type;
    if (t === 'router') {
      appendTraceLine(traceBody, 'router', 'router',
        `intent=<b>${ev.intent}</b> · 信心 ${(ev.confidence*100).toFixed(0)}% · ${escape(ev.reasoning || '')}`);
    } else if (t === 'complete' && ev.intent === 'after_sales') {
      const link = document.createElement('a');
      link.href = '/returns';
      link.textContent = '申请退货或查看工单进度 →';
      bubble.append(document.createElement('br'), link);
    } else if (t === 'agent_start') {
      appendTraceLine(traceBody, 'agent_start', ev.agent, escape(ev.description || ''));
    } else if (t === 'thought') {
      appendTraceLine(traceBody, 'thought', ev.agent, escape(ev.content || ''));
    } else if (t === 'tool_call') {
      const argStr = JSON.stringify(ev.args || {}).slice(0, 80);
      appendTraceLine(traceBody, 'tool_call', ev.agent,
        `<code>${escape(ev.tool)}</code> ${escape(argStr)}`);
    } else if (t === 'tool_result') {
      appendTraceLine(traceBody, 'tool_result', ev.agent,
        `<span class="muted">${escape(ev.preview || '')}</span>`);
    } else if (t === 'preference') {
      appendTraceLine(traceBody, 'thought', 'understand',
        `偏好：${escape(JSON.stringify(ev.data).slice(0, 200))}`);
    } else if (t === 'recommendations') {
      appendTraceLine(traceBody, 'thought', 'generate',
        `生成 ${ev.data.length} 条推荐`);
    } else if (t === 'answer') {
      answerBuf = ev.content || '';
      bubble.innerHTML = marked.parse(answerBuf);
      scrollToBottom();
    } else if (t === 'error') {
      bubble.innerHTML = `<span style="color:var(--danger)">出错：${escape(ev.message || '')}</span>`;
    }
    scrollToBottom();
  }
}

// ==== 启动 ====
loadUsers().catch(e => console.error(e));
