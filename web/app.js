/* Smart Pantry web app — vanilla JS, no build step (it is served straight from the Pi). */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const api = async (path, opts = {}) => {
  const res = await fetch(path, {
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  let data = null;
  try { data = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error((data && data.error) || `Request failed (${res.status})`);
  return data;
};
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const state = { items: [], knownIds: new Set(), firstLoad: true, view: "fridge", lastRecipes: null };

/* ------------------------------------------------------------------ freshness */
const freshColor = (f) => (f == null ? "var(--muted)" : `hsl(${Math.round(120 * f)} 62% 42%)`);
function daysText(d) {
  if (d == null) return "";
  if (d <= 0) return "past date";
  if (d < 1) return "today";
  return `${Math.round(d)}d`;
}
function daysLong(d) {
  if (d == null) return "No expiry date";
  if (d <= 0) return "Past its date";
  if (d < 1) return "Use today";
  const n = Math.round(d);
  return `${n} day${n === 1 ? "" : "s"} left`;
}

/* ------------------------------------------------------------------ fridge grid */
function tileHTML(it) {
  const pct = it.freshness == null ? 100 : Math.max(3, Math.round(it.freshness * 100));
  const media = it.image_url
    ? `<img src="${esc(it.image_url)}" alt="" loading="lazy" draggable="false">`
    : `<span aria-hidden="true">${it.emoji}</span>`;
  const pending = it.enriched === 0 ? `<p class="sub">Looking up product…</p>` : "";
  const unknown = it.source === "unknown"
    ? `<button class="name-me" type="button" data-name-me>Name it</button>` : "";
  return `
    <article class="tile" data-id="${it.id}" tabindex="0"
             aria-label="${esc(it.name)}, ${esc(daysLong(it.days_left))}. Press Enter for details.">
      <div class="photo">${media}
        ${it.days_left != null ? `<span class="days">${daysText(it.days_left)}</span>` : ""}
        ${it.quantity > 1 ? `<span class="qty">×${it.quantity}</span>` : ""}
      </div>
      <div class="fresh" role="img" aria-label="${pct}% shelf life left">
        <span style="width:${pct}%;background:${freshColor(it.freshness)}"></span>
      </div>
      <div class="label">
        <p class="name">${esc(it.name)}</p>
        ${pending || `<p class="sub">${esc(daysLong(it.days_left))}</p>`}
        ${unknown}
      </div>
    </article>`;
}

function renderGrid() {
  const grid = $("#grid");
  const items = state.items;
  $("#empty").hidden = items.length > 0;
  $("#swipeHint").hidden = items.length === 0;
  $("#fridgeCount").textContent = items.length ? items.length : "";
  grid.innerHTML = items.map((it) => `<div class="slot">${tileHTML(it)}</div>`).join("");

  if (!state.firstLoad) {
    for (const it of items) {
      if (!state.knownIds.has(it.id)) grid.querySelector(`[data-id="${it.id}"]`)?.classList.add("flash");
    }
  }
  state.knownIds = new Set(items.map((i) => i.id));
  state.firstLoad = false;

  grid.querySelectorAll(".tile").forEach(attachSwipe);
  const urgent = items.filter((i) => i.level === "red" && i.source !== "unknown").length;
  const chef = $("#chefBtn");
  chef.dataset.urgent = urgent > 0;
  $("#chefText").textContent = urgent > 0
    ? `Use up ${urgent} item${urgent === 1 ? "" : "s"}`
    : "What to cook";
}

async function loadItems() {
  try {
    state.items = await api("/api/items");
    renderGrid();
  } catch (e) {
    toast(`Couldn't load the fridge: ${e.message}`);
  }
}
let refreshTimer;
const scheduleRefresh = () => { clearTimeout(refreshTimer); refreshTimer = setTimeout(() => { loadItems(); if (state.view === "stats") loadStats(); }, 250); };

/* ------------------------------------------------------------------ swipe */
function attachSwipe(tile) {
  const slot = tile.parentElement;
  let startX = 0, startY = 0, dx = 0, dragging = false, pointerId = null, moved = false;

  tile.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || e.target.closest("[data-name-me]")) return;
    startX = e.clientX; startY = e.clientY; dx = 0; dragging = false; moved = false; pointerId = e.pointerId;
  });
  tile.addEventListener("pointermove", (e) => {
    if (e.pointerId !== pointerId) return;
    const mx = e.clientX - startX, my = e.clientY - startY;
    if (!dragging) {
      if (Math.abs(mx) > 10 && Math.abs(mx) > Math.abs(my) * 1.3) {
        dragging = true; moved = true;
        tile.setPointerCapture(pointerId);
        tile.classList.add("dragging");
      } else if (Math.abs(my) > 10) { pointerId = null; return; } // vertical scroll wins
      else return;
    }
    dx = mx;
    tile.style.transform = `translateX(${dx}px) rotate(${dx / 30}deg)`;
    slot.dataset.swipe = dx > 0 ? "right" : "left";
  });
  const end = (e) => {
    if (e.pointerId !== pointerId) return;
    pointerId = null;
    if (!dragging) return;
    dragging = false;
    tile.classList.remove("dragging");
    const threshold = Math.min(110, tile.offsetWidth * 0.42);
    if (Math.abs(dx) > threshold) {
      const dir = dx > 0 ? 1 : -1;
      tile.style.transform = `translateX(${dir * window.innerWidth}px) rotate(${dir * 18}deg)`;
      tile.style.opacity = "0";
      resolveItem(Number(tile.dataset.id), dir > 0 ? "consume" : "waste");
    } else {
      tile.style.transform = "";
      delete slot.dataset.swipe;
    }
  };
  tile.addEventListener("pointerup", end);
  tile.addEventListener("pointercancel", end);
  tile.addEventListener("click", (e) => {
    if (moved) { moved = false; return; }
    if (e.target.closest("[data-name-me]")) { openItem(Number(tile.dataset.id), true); return; }
    openItem(Number(tile.dataset.id));
  });
  tile.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openItem(Number(tile.dataset.id)); }
    if (e.key === "ArrowRight") resolveItem(Number(tile.dataset.id), "consume");
    if (e.key === "ArrowLeft") resolveItem(Number(tile.dataset.id), "waste");
  });
}

async function resolveItem(id, action) {
  const item = state.items.find((i) => i.id === id);
  try {
    await api(`/api/items/${id}/${action}`, { method: "POST" });
    if (navigator.vibrate) navigator.vibrate(action === "consume" ? 20 : [20, 60, 20]);
    toast(`${item ? item.name : "Item"} marked ${action === "consume" ? "eaten" : "wasted"}`, "Undo", async () => {
      await api(`/api/items/${id}/restore`, { method: "POST" });
      toast(`${item ? item.name : "Item"} is back in the fridge`);
      scheduleRefresh();
    });
  } catch (e) {
    toast(e.message);
  }
  scheduleRefresh();
}

/* ------------------------------------------------------------------ item sheet */
let currentItem = null;
function openItem(id, focusName = false) {
  const it = state.items.find((i) => i.id === id);
  if (!it) return;
  currentItem = it;
  $("#itemMedia").innerHTML = it.image_url ? `<img src="${esc(it.image_url)}" alt="">` : `<span aria-hidden="true">${it.emoji}</span>`;
  $("#itemName").value = it.source === "unknown" ? "" : it.name;
  $("#itemName").placeholder = it.source === "unknown" ? "What is it? e.g. Tomato" : "";
  $("#itemDays").value = it.days_left == null ? "" : Math.max(0, it.days_left);
  $("#itemQty").value = it.quantity;
  const added = new Date(it.added_at * 1000).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" });
  const src = { barcode: `barcode ${it.barcode}`, yolo: `camera (${Math.round((it.confidence || 0) * 100)}% sure)`, manual: "added by hand", unknown: "camera, not recognised" }[it.source];
  $("#itemMeta").textContent = `Added ${added} · ${src}`;
  $("#itemDialog").showModal();
  if (focusName) $("#itemName").focus();
}

$("#itemForm").addEventListener("submit", async (e) => {
  const action = e.submitter?.value;
  const it = currentItem;
  if (!it || action === "close") return;
  e.preventDefault();
  try {
    if (action === "save") {
      const body = {};
      const name = $("#itemName").value.trim();
      if (name && name !== it.name) body.name = name;
      const days = $("#itemDays").value;
      if (days !== "" && Number(days) !== Math.max(0, it.days_left ?? -1)) body.days_left = Number(days);
      const qty = Number($("#itemQty").value);
      if (qty && qty !== it.quantity) body.quantity = qty;
      if (Object.keys(body).length) {
        await api(`/api/items/${it.id}`, { method: "PATCH", body });
        toast("Changes saved");
      }
    } else if (action === "discard") {
      await api(`/api/items/${it.id}`, { method: "DELETE" });
      toast(`${it.name} deleted`);
    } else {
      $("#itemDialog").close();
      return resolveItem(it.id, action);
    }
    $("#itemDialog").close();
    scheduleRefresh();
  } catch (err) {
    toast(err.message);
  }
});

/* ------------------------------------------------------------------ manual add */
$("#addForm").addEventListener("submit", async (e) => {
  if (e.submitter?.value !== "add") return;
  e.preventDefault();
  const f = new FormData(e.target);
  try {
    const it = await api("/api/items", { method: "POST", body: {
      name: f.get("name"), days: f.get("days") || null, quantity: Number(f.get("quantity") || 1),
    } });
    e.target.reset();
    $("#addDialog").close();
    toast(`${it.name} added`);
    scheduleRefresh();
  } catch (err) { toast(err.message); }
});

/* ------------------------------------------------------------------ scan with the phone */
// Opens the phone's own camera app (autofocus), so it works over plain http on the LAN,
// where live camera access (getUserMedia) would be blocked without HTTPS.
async function shrink(file, max = 2000) {
  const img = await createImageBitmap(file);
  const scale = Math.min(1, max / Math.max(img.width, img.height));
  const c = document.createElement("canvas");
  c.width = Math.round(img.width * scale);
  c.height = Math.round(img.height * scale);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
}
$("#scanInput").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const btn = e.target.closest("label");
  btn.classList.add("busy");
  toast("Reading barcode…");
  try {
    let blob = file;
    try { blob = await shrink(file); } catch { /* old browser: send the original */ }
    const fd = new FormData();
    fd.append("photo", blob, "scan.jpg");
    const res = await fetch("/api/scan", { method: "POST", body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Scan failed (${res.status})`);
    if (navigator.vibrate) navigator.vibrate(30);
    toast(`Added ${data.items.map((i) => i.name).join(", ")}`);
    scheduleRefresh();
  } catch (err) {
    toast(err.message);
  } finally {
    btn.classList.remove("busy");
  }
});

/* ------------------------------------------------------------------ chef */
function recipeHTML(r, idx, itemsById) {
  const uses = r.uses_item_ids.map((id) => `<li>${esc(itemsById[id] || `item ${id}`)}</li>`).join("")
    + r.uses_staples.map((s) => `<li class="staple">${esc(s)}</li>`).join("");
  return `
    <article class="recipe">
      <h3>${esc(r.title)}</h3>
      <p class="meta">${r.minutes} min · serves ${r.servings}</p>
      <ul class="uses" aria-label="Uses">${uses}</ul>
      ${r.why ? `<p class="why">${esc(r.why)}</p>` : ""}
      <ol>${r.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol>
      <button class="btn eat" type="button" data-cook="${idx}">I cooked this</button>
    </article>`;
}

async function runChef() {
  const box = $("#recipes");
  const again = $("#chefAgain");
  box.innerHTML = `<p class="loading">Thinking about what to cook…</p>`;
  $("#chefMeta").textContent = "";
  again.disabled = true;
  if (!$("#chefDialog").open) $("#chefDialog").showModal();
  try {
    const res = await api("/api/recipes", { method: "POST" });
    state.lastRecipes = res;
    const byId = Object.fromEntries(res.items.map((i) => [i.id, i.name]));
    $("#chefMeta").textContent = `Built around ${res.items.map((i) => i.name).join(", ")}.`;
    box.innerHTML = res.recipes.map((r, i) => recipeHTML(r, i, byId)).join("");
  } catch (e) {
    box.innerHTML = `<p class="error">${esc(e.message)}</p>`;
  } finally {
    again.disabled = false;
  }
}
$("#chefBtn").addEventListener("click", runChef);
$("#chefAgain").addEventListener("click", runChef);
$("#recipes").addEventListener("click", async (e) => {
  const btn = e.target.closest("[data-cook]");
  if (!btn || !state.lastRecipes) return;
  const recipe = state.lastRecipes.recipes[Number(btn.dataset.cook)];
  btn.disabled = true;
  try {
    const res = await api("/api/recipes/cook", { method: "POST", body: { item_ids: recipe.uses_item_ids } });
    const n = res.used.length;
    btn.textContent = "Cooked";
    toast(`Nice. Took ${n} item${n === 1 ? "" : "s"} out of the fridge.`);
    scheduleRefresh();
  } catch (err) {
    btn.disabled = false;
    toast(err.message);
  }
});

/* ------------------------------------------------------------------ stats */
async function loadStats() {
  try {
    const s = await api("/api/stats");
    const c = s.current;
    const total = c.consumed + c.wasted;
    $("#statHero").innerHTML = `
      <div class="figure rate"><b>${total ? Math.round(c.waste_rate * 100) : 0}%</b>
        <span>of food thrown away this month${total ? "" : " (nothing logged yet)"}</span></div>
      <div class="figure"><b>${c.consumed}</b><span>eaten</span></div>
      <div class="figure"><b>${c.wasted}</b><span>wasted</span></div>`;
    const max = Math.max(1, ...s.months.map((m) => m.consumed + m.wasted));
    $("#bars").innerHTML = s.months.length
      ? s.months.map((m) => {
          const label = new Date(`${m.month}-01T12:00:00`).toLocaleDateString(undefined, { month: "short" });
          return `<div class="bar" title="${m.consumed} eaten, ${m.wasted} wasted">
            <div class="stack" style="height:${((m.consumed + m.wasted) / max) * 100}%">
              <div class="s-eat" style="flex:${m.consumed}"></div><div class="s-waste" style="flex:${m.wasted}"></div>
            </div><small>${label}</small></div>`;
        }).join("")
      : `<p class="meta">Swipe items away to start building your history.</p>`;
    if (s.months.length) {
      if (!$(".legend")) $("#bars").insertAdjacentHTML("afterend",
        `<div class="legend"><span><i style="background:var(--eat)"></i>Eaten</span><span><i style="background:var(--waste)"></i>Wasted</span></div>`);
    }
    $("#topWasted").innerHTML = s.top_wasted.length
      ? s.top_wasted.map((t) => `<li>${esc(t.name)} <span class="meta">×${t.quantity}</span></li>`).join("")
      : `<li class="meta" style="list-style:none;margin-left:-22px">Nothing wasted this month.</li>`;
  } catch (e) { toast(e.message); }
}

/* ------------------------------------------------------------------ scanner status & settings */
const STATE_TEXT = { idle: "Scanner ready", motion: "Something moved", scanning: "Scanning…", cooldown: "Saved — take it away" };
async function loadStatus() {
  try {
    const s = await api("/api/status");
    const sc = s.scanner;
    const pill = $("#scannerPill");
    pill.dataset.state = !sc.online ? "offline" : (sc.state === "scanning" || sc.state === "motion") ? "scanning" : "online";
    $("#scannerText").textContent = sc.online ? (STATE_TEXT[sc.state] || "Scanner ready") : "Scanner offline";
    state.status = s;
    if ($("#settingsDialog").open) renderSettings();
  } catch {
    $("#scannerPill").dataset.state = "offline";
    $("#scannerText").textContent = "Pi unreachable";
  }
}

async function renderSettings() {
  const s = state.status || { scanner: {} };
  const sc = s.scanner;
  const rows = [
    ["Status", sc.online ? (STATE_TEXT[sc.state] || sc.state) : "Offline"],
    ["Frame rate", sc.fps != null ? `${sc.fps} fps` : "–"],
    ["Recogniser speed", sc.yolo_ms ? `${sc.yolo_ms} ms per frame (${sc.yolo_backend})` : (sc.yolo === false ? "Barcodes only" : "–")],
    ["CPU temperature", sc.cpu_temp != null ? `${sc.cpu_temp} °C${sc.cpu_temp >= 80 ? " — throttling, add a heatsink" : ""}` : "–"],
    ["Scanned since start", sc.scans ?? "–"],
    ["Barcode reader", (sc.barcode_backends || []).join(", ") || "–"],
    ["Recipe ideas from", s.llm_provider === "mock" ? "Built-in templates (no API key)" : s.llm_provider],
  ];
  $("#statusList").innerHTML = rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${esc(v)}</dd>`).join("");
  const prev = $("#preview");
  prev.hidden = !s.preview;
  if (s.preview) prev.src = `/api/preview.jpg?t=${Date.now()}`;
  const staples = await api("/api/staples");
  $("#staples").innerHTML = staples.map((st) =>
    `<li>${esc(st.name)}<button type="button" data-staple="${st.id}" aria-label="Remove ${esc(st.name)}">✕</button></li>`).join("");
}
$("#scannerPill").addEventListener("click", () => { $("#settingsDialog").showModal(); renderSettings(); });
$("#staples").addEventListener("click", async (e) => {
  const b = e.target.closest("[data-staple]");
  if (!b) return;
  await api(`/api/staples/${b.dataset.staple}`, { method: "DELETE" });
  renderSettings();
});
$("#stapleForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const name = new FormData(e.target).get("name");
  try { await api("/api/staples", { method: "POST", body: { name } }); e.target.reset(); renderSettings(); }
  catch (err) { toast(err.message); }
});

/* ------------------------------------------------------------------ toast */
let toastTimer;
function toast(text, actionLabel, onAction) {
  const el = $("#toast"), btn = $("#toastAction");
  $("#toastText").textContent = text;
  btn.hidden = !actionLabel;
  btn.textContent = actionLabel || "";
  btn.onclick = onAction ? async () => { el.hidden = true; try { await onAction(); } catch (e) { toast(e.message); } } : null;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, actionLabel ? 6000 : 3000);
}

/* ------------------------------------------------------------------ tabs, dialogs, live updates */
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  state.view = t.dataset.view;
  document.querySelectorAll(".tab").forEach((x) => x.setAttribute("aria-selected", x === t));
  $("#viewFridge").hidden = state.view !== "fridge";
  $("#viewStats").hidden = state.view !== "stats";
  if (state.view === "stats") loadStats();
}));
document.addEventListener("click", (e) => {
  const open = e.target.closest("[data-open]");
  if (open) $(`#${open.dataset.open}`).showModal();
  if (e.target.closest("[data-close]")) e.target.closest("dialog").close();
  if (e.target.tagName === "DIALOG") e.target.close(); // tap on backdrop
});

function connectStream() {
  if (!window.EventSource) { setInterval(scheduleRefresh, 5000); return; }
  const es = new EventSource("/api/stream");
  es.addEventListener("change", (e) => {
    scheduleRefresh();
    const evs = JSON.parse(e.data);
    if (evs.some((x) => x.type === "added")) loadStatus();
  });
  es.onerror = () => { /* browser reconnects automatically (retry: 3000) */ };
}

loadItems();
loadStatus();
connectStream();
setInterval(loadStatus, 5000);
setInterval(loadItems, 60000); // freshness bars drain over time
// Phones pause background tabs and drop the event stream: catch up when the app is shown again.
document.addEventListener("visibilitychange", () => { if (!document.hidden) { loadItems(); loadStatus(); } });
