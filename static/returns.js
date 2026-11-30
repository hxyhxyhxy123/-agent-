"use strict";
const el = id => document.getElementById(id);
const stages = {order_verified:"订单归属及签收状态已核对", draft:"待顾客确认", submitted:"待人工审核", approved:"审核通过", rejected:"审核未通过"};
const reasons = {quality:"商品质量问题", unwanted:"不再需要"};
let token = "";
let selected = "";
let role = "";
const intakeTraces = new Map();

async function api(path, body) {
  const init = {headers:{Authorization:"Bearer " + token}, cache:"no-store"};
  if (body !== undefined) {
    init.method = "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  const response = await fetch("/api/returns/" + path, init);
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "请求参数有误");
  return data;
}
function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}
async function action(fn) {
  if (document.body.dataset.busy) return;
  document.body.dataset.busy = "1";
  const controls = [...document.querySelectorAll("button")];
  controls.forEach(b => b.disabled = true);
  el("notice").textContent = "";
  try { await fn(); }
  catch (error) { el("notice").textContent = error.message; }
  finally {
    delete document.body.dataset.busy;
    controls.forEach(b => b.disabled = false);
  }
}
function makeButton(text, fn, style) {
  const button = element("button", text);
  button.className = style;
  button.onclick = () => action(fn);
  return button;
}
function showCase(item) {
  selected = item.run_id;
  const root = el("detail");
  root.replaceChildren(element("strong", "订单 " + item.order_id + " · " + stages[item.status]),
    element("p", "商品：" + (item.product_name || "暂无资料") + " · " + (item.order_status || "状态未知")),
    element("p", "原因：" + reasons[item.reason]),
    element("p", "受理规则：" + item.policy + " · 仅受理已签收订单，退货资格由客服审核。"),
    element("small", "工单编号 " + item.run_id));
  const intake = intakeTraces.get(item.run_id);
  if (intake) {
    root.append(element("small", "申请追踪号 " + intake.trace_id));
    const steps = element("ol", "");
    root.append(makeButton("查看工具执行轨迹", async () => {
      const trajectory = await api("tasks/" + encodeURIComponent(intake.task_id) + "/trajectory");
      steps.replaceChildren(...trajectory.steps.map(s => element("li", s.tool + " → " + s.observation)));
    }, "case"), steps);
  }
  const history = element("ol", "");
  item.events.forEach(e => history.append(element("li", e.at + " UTC · " + stages[e.stage])));
  root.append(history);
  const path = "cases/" + item.run_id;
  async function advance(suffix, body) {
    await api(path + suffix, body);
    await reload();
  }
  if (item.status === "draft" && role === "customer") {
    root.append(makeButton("确认提交申请", () => advance("/confirm", {}), "action"));
  }
  if (item.status === "submitted" && role === "reviewer") {
    root.append(makeButton("审核通过", () => advance("/review", {decision:"approved"}), "action"),
      makeButton("驳回申请", () => advance("/review", {decision:"rejected"}), ""));
  }
}
async function reload() {
  const data = await api("workspace");
  role = data.role;
  el("identity").textContent = (role === "reviewer" ? "审核员 " : "顾客 ") + data.subject;
  el("listTitle").textContent = role === "reviewer" ? "审核队列" : "我的工单";
  el("prepare").hidden = role !== "customer";
  el("agentForm").hidden = !data.skills;
  el("salesForm").hidden = !(data.skills || []).some(skill => skill.key === "sales-breakdown/v1");
  el("desk").hidden = false;
  el("access").hidden = true;
  el("cases").replaceChildren();
  for (const item of data.cases) {
    el("cases").append(makeButton(item.order_id + " · " + stages[item.status],
      async () => showCase(await api("cases/" + item.run_id)), "case"));
  }
  if (!data.cases.length) el("cases").textContent = "暂无工单";
  if (selected) showCase(await api("cases/" + selected));
}
el("access").onsubmit = event => {
  event.preventDefault();
  action(async () => {
    token = el("credential").value.trim();
    await reload();
    el("credential").value = "";
  });
};
el("prepare").onsubmit = event => {
  event.preventDefault();
  action(async () => {
    const item = await api("cases", {order_id:el("order").value.trim(), reason:el("reason").value});
    selected = item.run_id;
    if (item.trace_id) intakeTraces.set(item.run_id, {task_id:item.task_id, trace_id:item.trace_id});
    await reload();
  });
};
el("refresh").onclick = () => action(reload);
el("logout").onclick = () => location.reload();

el("salesForm").onsubmit = event => {
  event.preventDefault();
  action(async () => {
    const result = await api("sales?dimension=" + encodeURIComponent(el("dimension").value));
    const list = element("ul", "");
    for (const row of result.rows) {
      list.append(element("li", row.segment + " · " + row.orders_count + " 单 · ¥" +
        row.gross_order_amount + " · 依据订单 " + row.example_order_id));
    }
    el("salesResult").replaceChildren(element("p", "订单原始金额汇总，含已取消订单。"), list);
  });
};

el("agentForm").onsubmit = event => {
  event.preventDefault();
  action(async () => {
    const result = await api("assistant", {runtime:el("runtime").value,question:el("question").value.trim()});
    el("agentAnswer").textContent = result.answer;
  });
};
