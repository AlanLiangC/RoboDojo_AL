"use strict";
const $ = (id) => document.getElementById(id);
const paths = {
  desk: "M3 3h7v8H3zM14 3h7v5h-7zM3 15h7v6H3zM14 12h7v9h-7z",
  box: "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5v5",
  twin: "m12 2 10 5-10 5L2 7ZM2 12l10 5 10-5M2 17l10 5 10-5",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6M12 7v6l3 2",
  settings: "M3 6h4m4 0h10M3 12h10m4 0h4M3 18h4m4 0h10M7 4h4v4H7zM13 10h4v4h-4zM7 16h4v4H7z",
  reset: "M3 10a9 9 0 1 1 2 8M3 4v6h6",
  monitor: "M4 4h16q2 0 2 2v9q0 2-2 2H4q-2 0-2-2V6q0-2 2-2ZM12 17v4M7 21h10m-14-10h5l2-4 3 7 2-4h6",
  terminal: "m4 6 6 6-6 6m9 0h7",
  expand: "M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6",
  arrow: "M4 12h16m-6-6 6 6-6 6",
  down: "m6 9 6 6 6-6",
  right: "m9 6 6 6-6 6",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  x: "M5 5l14 14M19 5 5 19",
  search: "M18 10a8 8 0 1 1-16 0 8 8 0 1 1 16 0m-2 6 6 6",
  gpu: "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3m7 4h-3m3 6h-3M9 19v3m6-3v3M2 9h3m-3 6h3",
  play: "M6 4v16l14-8Z",
  pause: "M6 4h4v16H6zM14 4h4v16h-4z",
  stop: "M5 5h14v14H5z",
  check: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0m-13 0 3 3 5-6",
  target: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0m-5 0a4 4 0 1 1-8 0 4 4 0 0 1 8 0",
  time: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M12 6v6l4 2",
  chart: "M4 20V10m5 10V5m6 15v-7m5 7V3",
  bolt: "M13 2 3 14h8l-1 8 11-13h-9Z",
  act: "M2 18 11 3h3l8 15h-5l-5-9-5 9Zm8 2 2-4 2 4z",
  xvla: "M2 4h6l14 16h-6zM16 4h6l-6 7-3-3zM2 20l6-7 3 3-3 4z",
  orbit: "M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0m-11 0C-6 24 13 19 21 8c3-5-4-4-9-1",
  wave: "M2 10v4m4-9v14m4-17v20m4-16v12m4-14v16m4-11v6",
};
function icon(k, size = 17) {
  return `<i aria-hidden="true"><svg width="${size}" height="${size}" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" stroke-linecap="round" fill="${["play", "pause", "stop"].includes(k) ? "currentColor" : "none"}"><path d="${paths[k]}"/></svg></i>`;
}
document.querySelectorAll("[data-i]").forEach((n) => (n.outerHTML = icon(n.dataset.i, 18)));
const esc = (s) =>
  String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const labels = {
  act: ["ACT", "时序聚合", "act", 0],
  chunk: ["ACT · 分块", "每次执行 50 步动作", "act", 0],
  smolvla: ["SmolVLA", "关节控制 · 50 步预测", "wave", 1],
  xvla: ["X-VLA", "末端位姿 · 30 步预测", "xvla", 2],
  vpp2: ["VPP2", "Video + Action2B · EE16 · 24 步重规划", "wave", 1],
  fastwam: ["FastWAM", "关节控制 · 24 步预测", "bolt", 3],
  sgr_general: ["SGR-WAM · 多任务", "独立模型，按预测的语义后果选择候选", "target", 0],
  sgr_general_first: ["SGR-WAM · 首候选", "同一联合模型，只记录分数", "target", 2],
  sgr_bc: ["SGR-WAM · 动作基线", "只训练动作生成，未使用语义标签", "target", 1],
  sgr: ["SGR 投币原型", "腕部图像预测结果，必要时重抓", "target", 0],
  sgr_open: ["SGR-WAM 对照", "只记录预测，始终向前执行", "target", 2],
  sgr_miss: ["SGR-WAM 空抓实验", "首次下探受限，允许重抓", "target", 3],
  sgr_miss_open: ["SGR-WAM 空抓对照", "首次下探受限，始终向前执行", "target", 3],
  sgr_probe: ["SGR-WAM 单分数", "仅按搬运分数决定是否重抓", "target", 1],
  sgr_probe_miss: ["SGR-WAM 单分数空抓", "首次下探受限，只用搬运分数", "target", 3],
  sgr_fastwam: ["FastWAM + SGR", "首次未带起时由小模型接管", "bolt", 0],
  sgr_fastwam_open: ["FastWAM + SGR 对照", "记录搬运分数，保留原动作块", "bolt", 2],
  sgr_fastwam_refresh: ["FastWAM 即时重规划", "低分时清空缓存，原模型立即重算", "bolt", 1],
  adaptive: ["DojoNet A", "继承 G · 腕部视觉动态修正", "wave", 0],
  coupled: ["Coupled", "实验 · 双臂共享视觉反馈", "wave", 2],
  blackbox: ["BlackBox", "实验 · 零训练随机循环网络", "wave", 2],
  dojonetg: ["DojoNet G", "免训练 · 主动观察与双臂交接", "wave", 0],
  dojonet: ["DojoNet", "免训练 · 端到端神经网络", "wave", 0],
  coinik: ["CoinIK", "免训练 · 主相机与腕部视觉", "orbit", 3],
  zero: ["零动作基线", "用于检查仿真链路", "target", 4],
  nearest: ["近邻示范", "首帧检索与关节跟踪", "twin", 2],
  expert: ["规划专家", "运动规划与原生判定", "orbit", 0],
};
const colors = ["#5df1ca", "#bc9afa", "#84afff", "#ffb778", "#91cdec", "#fa97c5"];
const suites = { arx_x5: "ARX X5 双臂", demo_clean: "标准场景", demo_randomized: "随机场景" };
const states = {
  completed: "已完成",
  running: "运行中",
  cancelled: "已停止",
  error: "异常",
  interrupted: "已中断",
};
const sources = { shared: "共享权重", project: "项目权重", remote: "待下载", unavailable: "无匹配权重" };
const nameOf = (k) => labels[k]?.[0] || k;
const mark = (k) => {
  const n = [...k].reduce((a, b) => ((a * 3) % 911) + b.charCodeAt(0), 0);
  const [, , sym, c] = labels[k] || [, , ["twin", "wave", "orbit", "box", "gpu", "target", "bolt"][n % 7], n % 6];
  return `<span class="mark" style="color:${colors[c]}">${icon(sym, 23)}</span>`;
};
const bytes = (n) =>
  n >= 1e9 ? (n / 1e9).toFixed(2) + " GB" : n >= 1e6 ? (n / 1e6).toFixed(1) + " MB" : Math.ceil(n / 1000) + " KB";
const clock = (s) => [Math.floor(s / 60), Math.floor(s % 60)].map((v) => String(v).padStart(2, "0")).join(":");
const pct = (rs) => (rs.length ? ((rs.filter((r) => r.success).length * 100) / rs.length).toFixed(1) + "%" : "—");
const option = (v, s, selected = false) => `<option value="${esc(v)}" ${selected ? "selected" : ""}>${esc(s)}</option>`;
const badge = (j) => `<span class="pill ${j.state}">${states[j.state]}</span>`;
let catalog,
  cfg,
  page = "desk",
  jobs = [],
  current = location.hash.slice(1),
  pending = false,
  online = false,
  version = 0;
let models = [],
  libTask = "deposit_coin",
  libSeed = 0,
  libSeedExplicit = false,
  filter = "all",
  libVersion = 0,
  logJob,
  toastId;
const active = () => jobs.find((j) => j.state === "running");
const job = () => jobs.find((j) => j.id === current);
const bench = () => catalog.benchmarks[cfg.benchmark];
const dojo = () => cfg.benchmark === "RoboDojo";
const modelFor = (k) => models.find((p) => p.id === (k === "chunk" ? "act" : k));
const running = (j) => j?.state === "running";
const downloading = (j) => j?.mode === "download";
async function api(path, data) {
  const r = await fetch(
    "api/" + path,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-Eval-Console": "1" },
          body: JSON.stringify(data),
        }
      : { cache: "no-store" },
  );
  if (!r.ok) {
    const d = await r.json().catch(() => null);
    throw Error(typeof d?.detail === "string" ? d.detail : "请求失败 " + r.status);
  }
  return path.endsWith("/logs") ? r.text() : r.json();
}
function toast(s) {
  clearTimeout(toastId);
  $("toast").textContent = s;
  $("toast").hidden = false;
  toastId = setTimeout(() => ($("toast").hidden = true), 4500);
}
function modal(title, html, logs = false) {
  $("caption").textContent = title;
  $("content").innerHTML = html;
  $("modal").classList.toggle("logs", logs);
  if (!$("modal").open) $("modal").showModal();
}
const closeDialog = () => $("modal").close();
$("close").onclick = closeDialog;
$("modal").onclick = (e) => {
  if (e.target === $("modal") && !e.target.matches(":hover")) closeDialog();
};
$("modal").onclose = () => (logJob = null);
function show(next) {
  page = next;
  history.replaceState(null, "", "#" + (page === "desk" ? current || "desk" : page));
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  $("desk").hidden = page !== "desk";
  $("library").hidden = page !== "library";
  $("records").hidden = page === "library";
  $("more").hidden = page !== "desk";
  $("scope").hidden = $("export").hidden = page !== "history";
  $("recTitle").innerHTML = icon("history", 19) + (page === "history" ? "运行记录" : "最近运行");
  if (page !== "desk") $("video").pause();
  if (page === "library") {
    if (models.length) renderLibrary();
    else loadModels();
  }
  renderJobs();
  window.scrollTo(0, 0);
}
document.querySelectorAll("[data-page]").forEach((b) => (b.onclick = () => show(b.dataset.page)));
async function loadModels() {
  const v = ++libVersion;
  models = [];
  renderConfig();
  renderLibrary();
  try {
    const list = await api("policies?task=" + encodeURIComponent(libTask) + "&seed=" + libSeed);
    if (v !== libVersion) return;
    models = list.sort((a, b) => Number(b.runnable) - Number(a.runnable));
    renderConfig();
    renderLibrary();
  } catch (e) {
    if (v === libVersion) {
      toast("策略库读取失败，正在重试");
      setTimeout(() => {
        if (v === libVersion) loadModels();
      }, 5000);
    }
  }
}
function configure(benchmark = "RoboDojo", record) {
  const b = catalog.benchmarks[benchmark],
    task = record?.task || b.default;
  cfg = {
    benchmark,
    task,
    policy: record?.policy || b.tasks[task][0],
    seed: record?.seed ?? b.seed,
    episodes: record?.episodes || 1,
    suite: record?.suite || b.suites[0],
  };
  if (dojo()) {
    libTask = task;
    libSeedExplicit = record?.policy === "vpp2";
    libSeed = cfg.seed;
    loadModels();
  } else renderConfig();
}
function builtinHint(policy) {
  if (dojo() && !catalog.builtins.includes(policy)) return "正在检查策略权重";
  if (policy === "coinik") return "81 个手填参数 · 双臂逆运动学";
  if (policy === "sgr_bc") return "独立动作模型 · 本地权重 · 三路 RGB 和双臂状态";
  if (policy.startsWith("sgr_general")) return "独立世界动作模型 · 本地联合权重 · 同时生成并评估多个动作块";
  if (policy.startsWith("sgr")) {
    const transfer = policy.includes("fastwam");
    const timing = policy.endsWith("refresh");
    const mode = timing ? "只提前重规划 · FastWAM 020000 · 权重种子 0" : transfer ? "迁移实验 · FastWAM 020000 · 权重种子 0" :
      policy.includes("miss") ? "干扰实验 · 不计入标准评测" : "标准场景 · 158 万参数";
    const page = timing ? "sgr-review/timing/" : transfer ? "sgr-review/fastwam.html" : "sgr-review/";
    return mode + ((timing ? catalog.sgrTiming : transfer ? catalog.sgrTransfer : catalog.sgrReview)
      ? `　<a href="${page}" target="_blank" rel="noopener" style="color:var(--mint)">对照回放 ↗</a>` : "");
  }
  const coin = ["1.38M 参数 · 三路 RGB · ONNX", "coin", "双版回放"];
  const review = {
    dojonet: coin,
    dojonetg: coin,
    adaptive: ["1.38M · 视觉反馈实验", "adaptive", "优化记录"],
    coupled: ["0.28M · 双臂共享视觉反馈", "coupled", "同场对照"],
    blackbox: ["1.92M · 随机循环网络 · 留出成功 0/8", "black", "实验记录"],
  }[policy];
  if (!review) return "内置策略 · 无需下载";
  const [hint, name, title] = review;
  if (!catalog[name + "Review"]) return hint;
  return hint + `　<a href="${name}-review/" target="_blank" rel="noopener" style="color:var(--mint)">${title} ↗</a>`;
}
function renderConfig() {
  const b = bench(),
    ids = b.tasks[cfg.task];
  if (!ids.includes(cfg.policy)) cfg.policy = ids[0];
  const p = dojo() ? modelFor(cfg.policy) : null;
  document
    .querySelectorAll("[data-bench]")
    .forEach((n) => n.classList.toggle("active", n.dataset.bench === cfg.benchmark));
  $("browse").hidden = !dojo();
  $("task").innerHTML = esc(cfg.task) + icon("down", 15);
  $("policy").innerHTML =
    mark(cfg.policy) +
    `<span><b>${nameOf(cfg.policy)}</b><small>${labels[cfg.policy][1]}</small></span>` +
    icon("down", 15);
  $("suite").innerHTML = b.suites.map((s) => option(s, suites[s], s === cfg.suite)).join("");
  $("seed").value = cfg.seed;
  $("seed").max = b.maxSeed;
  $("limits").innerHTML =
    icon("gpu", 15) +
    " GPU " +
    esc(catalog.gpu) +
    "　/　" +
    (dojo() ? "Isaac Sim" : "SAPIEN") +
    '<span class="grow"></span>最多 ' +
    b.maxEpisodes[cfg.task] +
    " 回合";
  $("episodes").max = b.maxEpisodes[cfg.task];
  $("episodes").value = cfg.episodes;
  const mismatch = p && !p.seeds.includes(cfg.seed);
  $("hint").innerHTML =
    icon(mismatch ? "x" : "check", 15) +
    (mismatch
      ? "可用种子为 " + p.seeds.join("、")
      : p
        ? (p.missing ? "需下载 " + bytes(p.missing) : sources[p.source] + " · " + bytes(p.bytes)) +
          "　/　" +
          (p.action === "ee" ? "末端" : "关节") +
          "控制" + (p.release ? "　/　" + p.release + (cfg.seed === p.officialSeed ? " · 官方种子" : " · 自选种子") : "")
        : builtinHint(cfg.policy));
  updateButton();
}
function updateButton() {
  const busy = active(),
    p = dojo() ? modelFor(cfg.policy) : null;
  const invalid =
    dojo() &&
    !catalog.builtins.includes(cfg.policy) &&
    (!p || !p.seeds.includes(cfg.seed));
  $("start").disabled = pending || !online || (!busy && invalid);
  $("start").classList.toggle("danger", !!busy && busy.id === current);
  $("start").innerHTML = busy
    ? busy.id === current
      ? icon("stop") + (downloading(busy) ? "停止下载" : "停止测评")
      : icon("arrow") + "查看当前运行"
    : icon("play") + (p?.missing ? "下载并测评" : "开始测评");
}
function setTask(t, lib) {
  if (lib && !dojo()) configure();
  cfg.task = t;
  if (dojo()) libTask = t;
  cfg.episodes = Math.min(cfg.episodes, bench().maxEpisodes[t]);
  if (dojo()) loadModels();
  else renderConfig();
}
function pickTask(lib) {
  const b = lib ? catalog.benchmarks.RoboDojo : bench(),
    tasks = Object.keys(b.tasks);
  modal(
    "选择任务 · " + tasks.length,
    `<label class="search">${icon("search")}<input type="search" id="searchTask" placeholder="输入任务名称"></label><div class="list" id="list"></div>`,
  );
  function fill() {
    $("list").innerHTML =
      tasks
        .filter((t) => t.includes($("searchTask").value.toLowerCase().trim()))
        .map(
          (t) =>
            `<button data-t="${esc(t)}" class="item ${t === (lib ? libTask : cfg.task) ? "active" : ""}">${esc(t)}</button>`,
        )
        .join("") || '<div class="empty">没有匹配的任务</div>';
  }
  $("searchTask").oninput = fill;
  fill();
  $("searchTask").focus();
  $("list").onclick = (e) => {
    const t = e.target.closest("button")?.dataset.t;
    if (t) {
      closeDialog();
      setTask(t, lib);
    }
  };
}
$("task").onclick = () => pickTask(false);
$("libtask").onclick = () => pickTask(true);
$("policy").onclick = () => {
  const ids = bench().tasks[cfg.task];
  modal(
    "选择策略",
    `<div class="list">${ids
      .map((k) => {
        const p = dojo() ? modelFor(k) : null;
        return `<button class="item ${k === cfg.policy ? "active" : ""}" data-k="${k}">${mark(k)}<span><b>${nameOf(k)}</b><small>${labels[k][1]}</small></span><span class="grow"></span><small>${p ? sources[p.source] + " · S" + (p.officialSeed ?? p.seed) : "内置"}</small></button>`;
      })
      .join("")}</div>` +
      (dojo() ? '<button class="bare accent" id="goLib">浏览全部官方权重 ' + icon("arrow") + "</button>" : ""),
  );
  $("content")
    .querySelectorAll("[data-k]")
    .forEach(
      (el) =>
        (el.onclick = () => {
          choose(el.dataset.k);
          closeDialog();
        }),
    );
  if ($("goLib"))
    $("goLib").onclick = () => {
      closeDialog();
      show("library");
    };
};
function choose(k) {
  const p = modelFor(k);

  cfg.policy = k;
  libSeedExplicit = false;
  const seed = p?.officialSeed ?? p?.seed ?? (k === "vpp2" ? 1 : cfg.seed);
  if (cfg.seed !== seed) {
    cfg.seed = libSeed = seed;
    toast((k === "vpp2" ? "已选用官方种子 " : "已切换到可用种子 ") + cfg.seed);
    loadModels();
  } else renderConfig();
}
document.querySelectorAll("[data-bench]").forEach((b) => (b.onclick = () => configure(b.dataset.bench)));
$("browse").onclick = () => show("library");
$("reset").onclick = () => configure();
$("suite").onchange = (e) => (cfg.suite = e.target.value);
$("seed").onchange = (e) => {
  if (e.target.checkValidity()) {
    cfg.seed = +e.target.value;
    if (dojo()) {
      libSeed = cfg.seed;
      libSeedExplicit = true;
      loadModels();
    }
  }
};
$("episodes").oninput = (e) => {
  if (e.target.checkValidity()) cfg.episodes = +e.target.value;
};
$("plus").onclick = () => {
  $("episodes").stepUp();
  cfg.episodes = +$("episodes").value;
};
$("minus").onclick = () => {
  $("episodes").stepDown();
  cfg.episodes = +$("episodes").value;
};
$("wave").innerHTML =
  '<defs><linearGradient id="fade"><stop stop-color="#5df1ca"/><stop offset=".55" stop-color="#58cbea"/><stop offset="1" stop-color="#9560ff"/></linearGradient></defs>' +
  Array.from({ length: 44 }, (_, i) => {
    const a = i / 43;
    return `<path d="M0 ${90 + i * 2} C185 ${220 - i * 4},230 ${-120 + i * 11},370 ${90 + a * 40} S560 ${-105 + a * 370},740 ${125 - i * 1.8}" fill="none" stroke="url(#fade)" opacity="${0.28 + a * 0.5}" stroke-width=".95"/>`;
  }).join("");
const tests = {
  all: ["全部", () => true],
  run: ["可测评", (p) => p.runnable],
  ready: ["本地已有", (p) => !p.missing && p.bytes],
  remote: ["需下载", (p) => p.missing > 0],
};
$("filters").innerHTML = Object.entries(tests)
  .map(([id, [title]]) => `<button data-filter="${id}">${title}</button>`)
  .join("");
$("filters").onclick = (e) => {
  if (e.target.dataset.filter) {
    filter = e.target.dataset.filter;
    renderLibrary();
  }
};
$("query").oninput = renderLibrary;
$("libseed").onchange = (e) => {
  libSeed = +e.target.value;
  libSeedExplicit = true;
  if (dojo()) cfg.seed = libSeed;
  loadModels();
};
function librarySeed(p) {
  return libSeedExplicit ? p.seed : (p.officialSeed ?? p.seed);
}
function cardWeights(p) {
  if (!p.bytes) return "当前任务无可用种子";
  const seed = librarySeed(p);
  const label = p.officialSeed == null
    ? "Seed " + seed + (seed !== libSeed ? "（已匹配）" : "")
    : (seed === p.officialSeed ? "官方" : "自选") + " Seed " + seed;
  return bytes(p.bytes) + "　/　" + label;
}
function renderLibrary() {
  if (page !== "library") return;
  $("libtask").innerHTML = esc(libTask) + icon("down");
  $("libseed").innerHTML = [0, 1, 2].map((s) => option(s, "Seed " + s, s === libSeed)).join("");
  $("stats").textContent = models.length
    ? `${models.length} 个策略　/　${models.filter(tests.run[1]).length} 个可测评　/　${models.filter(tests.ready[1]).length} 个本地已有权重`
    : "正在检查本地权重…";
  document.querySelectorAll("[data-filter]").forEach((b) => b.classList.toggle("active", b.dataset.filter === filter));
  const normalize = (value) => value.toLowerCase().replace(/[ _.-]/g, "");
  const q = normalize($("query").value);
  $("cards").innerHTML =
    models
      .filter(tests[filter][1])
      .filter((p) => normalize(p.name).includes(q))
      .map(
        (p) =>
          `<button class="panel card" data-id="${p.id}">
 <div class="row">${mark(p.id)}<span class="grow"></span><span class="pill ${p.runnable ? "ready" : ""}">${p.runnable ? "可测评" : p.integrated ? "暂不可用" : "仅权重"}</span></div>
 <div><b>${nameOf(p.id)}</b><br><small>${cardWeights(p)}</small></div>
 <footer class="row">${icon(p.missing ? "download" : p.bytes ? "check" : "x", 15)}${sources[p.source]}<span class="grow"></span>${p.runnable ? "配置与测评" : "权重详情"} ${icon("right", 14)}</footer></button>`,
      )
      .join("") || `<div class="empty">${models.length ? "未找到匹配的策略" : "正在读取策略库…"}</div>`;
}
$("cards").onclick = (e) => {
  const id = e.target.closest("button")?.dataset.id;
  if (id) details(modelFor(id));
};
function details(p) {
  const key = p.id,
    task = libTask,
    seed = librarySeed(p);
  const size = p.source === "shared" ? p.bytes + p.missing : p.missing;
  const episodes = dojo() ? cfg.episodes : 1;
  const config = { benchmark: "RoboDojo", suite: "arx_x5", task, seed, policy: key, episodes };
  const note = !p.bytes
    ? "该任务没有匹配的权重。"
    : !p.integrated
      ? "可下载官方权重。当前尚未接入这个策略的推理环境。"
      : !p.runnable
        ? "本地缺少推理环境或基础模型。"
        : labels[key][1] + "。" + (p.missing ? "测评前会下载缺少的文件。" : "测评将直接使用已有文件。");
  modal(
    "策略详情",
    `<div class="details">
 <div class="row">${mark(key)}<h2>${nameOf(key)}</h2><span class="grow"></span><a class="accent" href="${esc(p.url)}" target="_blank" rel="noopener">官方仓库 ${icon("arrow", 14)}</a></div>
 <aside>${[
   ["任务", task],
   ["权重", sources[p.source] + " · " + bytes(p.bytes)],
   ["版本", p.release || catalog.revision.slice(0, 9)],
   ["种子", p.seeds.length ? "Seed " + seed + "　/　可选 " + p.seeds.join("、") : "—"],
 ]
   .map(([k, v]) => `<div class="row">${k}<span class="grow"></span><b>${esc(v)}</b></div>`)
   .join("")}</aside>
 <p>${note}${p.release ? " 预测 32 步，执行 24 步，去噪 10 次。默认使用官方种子 1，可在工作台更改。权重大小包含 Wan 编码器。" : ""}</p>
 ${p.runnable ? `<button id="use" class="primary">${icon("settings")}在工作台配置</button><button id="runNow">${icon("play")}${p.missing ? "下载并测评" : "直接测评"} · ${episodes} 回合</button>` : ""}
 ${size ? `<button id="fetch">${icon("download")}${p.source === "shared" ? "下载项目副本" : "下载到项目"} · ${bytes(size)}</button>` : ""}
 </div>`,
  );
  if (p.runnable) {
    $("use").onclick = () => {
      closeDialog();
      configure("RoboDojo", config);
      show("desk");
    };
    $("runNow").onclick = () => {
      if (p.missing) confirmTransfer(config, p.missing, true);
      else launch(config);
    };
  }
  if (size) $("fetch").onclick = () => confirmTransfer(config, size, false, p.runnable);
}
function confirmTransfer(config, size, evaluate, alsoRun = false) {
  modal(
    "确认下载",
    `<div class="details"><h2>${nameOf(config.policy)} · ${bytes(size)}</h2>
 <span>${esc(config.task)}　/　Seed ${config.seed}</span>
 <p>从 ${config.policy === "vpp2" ? "ModelScope 直连" : "Hugging Face"} 获取本次所需文件，写入项目 checkpoints 目录。可中途停止，再次提交时续传。共享目录中的文件会保留。</p>
 <button id="confirm" class="primary">${icon("download")}${evaluate ? "下载并测评 · " + config.episodes + " 回合" : "仅下载"}</button>
 ${alsoRun ? `<button id="both">${icon("play")}下载并测评 · ${config.episodes} 回合</button>` : ""}</div>`,
  );
  $("confirm").onclick = () => launch(config, !evaluate);
  if (alsoRun) $("both").onclick = () => launch({ ...config, fetch: true });
}
async function launch(config, download = false) {
  if (pending) return;
  closeDialog();
  if (active()) {
    toast("请先等待或停止当前运行");
    return;
  }
  pending = true;
  updateButton();
  version++;
  try {
    const { policy, task, seed } = config;
    const j = await api(download ? "downloads" : "jobs", download ? { policy, task, seed } : config);
    version++;
    jobs = [j, ...jobs.filter((old) => old.id !== j.id)].slice(0, 100);
    selectJob(j);
  } catch (e) {
    toast(e.message);
  } finally {
    pending = false;
    updateButton();
  }
}
async function stop(j) {
  closeDialog();
  pending = true;
  updateButton();
  try {
    await api("jobs/" + j.id + "/stop", {});
    toast("正在停止进程…");
  } catch (e) {
    toast(e.message);
  } finally {
    pending = false;
    updateButton();
  }
}
$("form").onsubmit = (e) => {
  e.preventDefault();
  const a = active();
  if (a) {
    if (a.id !== current) {
      selectJob(a);
      return;
    }
    modal(
      "停止当前运行？",
      `<p>${esc(a.task)} · ${nameOf(a.policy)}<br>已完成的回合和下载进度会保留。</p><button id="confirm" class="danger">确认停止</button>`,
    );
    $("confirm").onclick = () => stop(a);
    return;
  }
  const p = dojo() ? modelFor(cfg.policy) : null;
  if (p?.missing) confirmTransfer({ ...cfg }, p.missing, true);
  else launch({ ...cfg });
};
function selectJob(j) {
  current = j.id;
  if (!downloading(j) || catalog.benchmarks.RoboDojo.tasks[j.task]?.includes(j.policy)) configure(j.benchmark, j);
  show("desk");
}
function exportData(data, filename) {
  const link = document.createElement("a");
  link.download = filename + ".json";
  link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function visibleJobs() {
  if (page === "desk") return jobs.slice(0, 5);
  const f = $("scope").value;
  return jobs.filter(
    (j) => !f || (f === "error" ? ["interrupted", "error"].includes(j.state) : (j.mode || "eval") === f),
  );
}
$("scope").onchange = renderJobs;
$("export").onclick = () => exportData(visibleJobs(), "RoboDojo-runs");
$("rows").onclick = (e) => {
  const id = e.target.closest("button")?.dataset.id;
  if (id) selectJob(jobs.find((j) => j.id === id));
};
$("ongoing").onclick = () => {
  if (active()) selectJob(active());
};
function updateHtml(id, html) {
  if ($(id)._html !== html) {
    $(id).innerHTML = html;
    $(id)._html = html;
  }
}
function renderJobs() {
  const a = active();
  $("ongoing").hidden = !a || (page === "desk" && a.id === current);
  if (a)
    updateHtml(
      "ongoing",
      `<button>${icon("monitor")}<span class="clip">${nameOf(a.policy)}　/　${esc(a.task)} · ${esc(a.progress.stage)}</span><span class="grow"></span>查看运行 ${icon("arrow")}</button>`,
    );
  const rows = visibleJobs();
  if (page !== "library")
    updateHtml(
      "rows",
      rows.length
        ? `<div class="entry top"><span>任务</span><span>策略</span><span>状态</span><span>回合</span><span>成功率</span><span>开始时间</span></div>` +
            rows
              .map((j) => {
                const d = downloading(j),
                  r = j.results;
                return `<button class="entry ${current === j.id ? "selected" : ""}" data-id="${j.id}"><span class="row">${j.progress.frame && !running(j) ? `<img src="api/jobs/${j.id}/live.jpg" loading="lazy" alt="">` : mark(j.policy)}<span>${esc(j.task)}<small>${d ? "权重下载" : j.benchmark} · Seed ${j.seed}</small></span></span>
 <span>${nameOf(j.policy)}</span>${badge(j)}<span>${d ? "—" : r.length + " / " + j.episodes}</span><span>${d ? "—" : pct(r)}</span><span>${new Date(j.created * 1000).toLocaleString("sv-SE").slice(5, 16)}</span>${icon("right")}</button>`;
              })
              .join("")
        : '<div class="empty">暂无运行记录</div>',
    );
  updateButton();
  if (page === "desk") monitor(job());
}
const video = $("video");
let mediaKey,
  frameKey,
  loading = false;
function controls() {
  $("play").innerHTML = icon(video.paused ? "play" : "pause", 16);
  $("seek").value = video.duration ? (1000 * video.currentTime) / video.duration : 0;
  $("position").textContent = clock(video.currentTime || 0);
  $("duration").textContent = clock(video.duration || 0);
}
for (const event of ["play", "pause", "timeupdate", "loadedmetadata", "emptied"])
  video.addEventListener(event, controls);
$("play").onclick = () =>
  video.paused ? video.play().catch(() => toast("当前浏览器无法播放，请下载 MP4")) : video.pause();
video.onclick = $("play").onclick;
$("seek").oninput = (e) => {
  if (video.duration) video.currentTime = (e.target.value * video.duration) / 1000;
};
$("speed").onclick = () => {
  video.defaultPlaybackRate = video.playbackRate = { 1: 1.5, 1.5: 2, 2: 0.5, 0.5: 1 }[video.playbackRate];
  $("speed").textContent = video.playbackRate + "×";
};
$("expand").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $("console").requestFullscreen();
  } catch {
    toast("浏览器不支持全屏");
  }
};
$("cameras").onclick = (e) => {
  if (e.target.dataset.cam) $("view").dataset.zoom = e.target.dataset.cam;
};
$("restore").onclick = () => delete $("view").dataset.zoom;
$("episode").onchange = () => monitor(job());
function preview(link) {
  if (frameKey === link || loading) return;
  loading = true;
  const img = new Image();
  img.onload = () => {
    if (mediaKey === link.split("?")[0]) {
      $("live").src = link;
      frameKey = link;
    }
    loading = false;
  };
  img.onerror = () => (loading = false);
  img.src = link;
}
function metric(i, k, value, color) {
  return `<div class="metric" style="--c:${colors[color]}">${icon(i, 16)}${k}<b>${value}</b></div>`;
}
function reportRun(j) {
  const w = j.weights;
  const items = [
    ["任务", j.task],
    ["策略", nameOf(j.policy)],
    ["场景", suites[j.suite]],
    ["种子", j.seed],
    ["开始时间", new Date(j.created * 1000).toLocaleString("sv-SE")],
  ];
  if (w)
    items.push(
      ["权重来源", sources[w.source] + " · " + bytes(w.bytes)],
      ["下载流量", bytes(w.downloadBytes)],
      ["权重版本", w.inference ? w.revision : w.revision.slice(0, 12)],
    );
  if (w?.inference)
    items.push(
      ["控制", "EE16 · BF16"],
      ["预测 / 执行", w.inference.horizon + " / " + w.inference.replan + " 步"],
      ["去噪步数", w.inference.steps],
      ["显存模式", w.placement === "streamed" ? "分层加载" : "全量驻留"],
    );
  const episodes = j.results
    .map(
      (r, i) =>
        `<button data-ep="${i + 1}" class="item"><span class="pill ${r.success ? "completed" : "error"}">${r.success ? "成功" : "未成功"}</span>回合 ${i + 1}<span class="grow"></span><small>${r.steps ?? r.frames} ${r.steps != null ? "步" : "帧"}　/　${(r.score * 100).toFixed(1)} 分</small>${icon("play", 14)}</button>`,
    )
    .join("");
  modal(
    "运行详情　#" + j.id.slice(0, 8),
    `<div class="details"><aside>${items.map(([k, v]) => `<div class="row">${k}<span class="grow"></span><b>${esc(v)}</b></div>`).join("")}</aside>
 ${w ? `<small class="dim">${esc(w.path)}</small>` : ""}
 ${episodes ? `<div><b>逐回合结果</b><div class="list">${episodes}</div></div>` : ""}
 <button id="saveReport">${icon("download")}导出 JSON</button></div>`,
  );
  $("saveReport").onclick = () => exportData(j, j.id);
  $("content")
    .querySelectorAll("[data-ep]")
    .forEach(
      (b) =>
        (b.onclick = () => {
          closeDialog();
          $("episode").value = b.dataset.ep;
          monitor(job());
          $("play").onclick();
        }),
    );
}
function decisions(job, episode) {
  const section = $("decisions");
  section.hidden = !job?.decisions;
  if (section.hidden) return;
  const rows = job.decisions.filter((d) => d.episode === (episode || job.progress.episode));
  const action = { retry: "重新抓取", carry: "继续搬运", hold: "停止推进", rescan: "重新观察并接管", refresh: "即时重规划" };
  const bar = (key, value) => {
    const pct = (Number(value) * 100).toFixed(1);
    return `<span class="forecast">${key} <b>${pct}%</b><i style="--amount:${pct}%"></i></span>`;
  };
  if (job.policy === "sgr_bc" || job.policy.startsWith("sgr_general")) {
    const meta = job.weights || {};
    const split = {seen: "训练任务", held_out: "整任务留出", new: "新任务"}[meta.taskSplit] || "";
    const progress = {push_T: "接近目标 ≥ 1 cm", press_by_number: "按键检查推进",
      insert_tubes: "试管抬升 ≥ 3 cm", stack_blocks: "积木抬升 ≥ 3 cm", deposit_coin: "硬币抬升 ≥ 3 cm"}[job.task];
    const goal = {native: "原生任务进展", lift: "刚体抬升", move: "刚体移动",
      progress: progress && job.task !== "press_by_number" ? progress + " 或原生进展" : progress || "局部进展（迁移）"}[meta.objective] || "标注事件";
    const caption = job.policy === "sgr_bc" ? "动作基线" : goal + " · " + (meta.decision === "rank" ? "按分数选择" : "保留首候选");
    const formatScore = score => score > 0 && score < 0.001 ? (score * 100).toExponential(1) : (score * 100).toFixed(1);
    const events = rows.map((d) => {
      const scores = d.scores.map((score, i) =>
        `<span class="${i === d.selected ? "selected" : ""}" title="候选 ${i+1} 预测分数 ${Number(score).toPrecision(5)}">${i+1} · ${formatScore(score)}%</span>`).join("");
      return `<button type="button" class="wam-step" data-step="${Number(d.step)}" ${episode ? 'title="定位到规划帧"' : "disabled"}>
        <span>${episode ? icon("play", 13) : ""}${Number(d.step)} 步</span>
        <span>预测 ${Number(d.horizon)} 步 · 执行 ${Number(d.execute)} 步</span>
        <span class="wam-scores">${scores || "未训练后果预测"}</span>
        <strong>选用 ${Number(d.selected)+1} 号</strong></button>`;
    }).join("");
    updateHtml("decisions",
      `<div class="row"><b>${caption}</b><span class="grow"></span>${split} ${meta.step ? "· 训练 " + Number(meta.step) + " 步" : ""}</div>` +
      `<div class="wam-events">${events || "等待模型生成第一个动作块"}</div>`);
    return;
  }
  const transfer = job.policy.includes("fastwam");
  const caption = job.policy.endsWith("refresh") ? "原模型重算" : transfer ? "FastWAM 迁移" : job.policy.includes("miss") ? "首次下探受限" : "无干扰";
  const mode = job.policy.endsWith("open") ? "只记录预测" : job.policy.includes("probe") ? "只用搬运分数" : "语义决策";
  updateHtml("decisions",
    `<div class="row"><b>${caption} · ${mode}</b><span class="grow"></span>${transfer ? "小模型对搬运的预测分数" : "预测 60 步后硬币抬高至少 8 cm 的概率"}</div>` +
    (rows.length ? rows.map((d) =>
      `<button type="button" data-step="${Number(d.step)}" ${episode ? 'title="定位到判断帧"' : "disabled"}>
      <span>${episode ? icon("play", 13) : ""}${Number(d.step)} 步 · ${d.hand === "left" ? "左腕" : "右腕"}</span>
      ${bar("搬运", d.carry)}${d.decision === "refresh" ? "<span>丢弃 " + Number(d.discarded) + " 步</span>" : d.attempt > 1 ? "<span>重抓次数已用完</span>" : transfer || job.policy.includes("probe") ? "<span>仅检查搬运</span>" : bar("重抓", d.retry)}
      <strong>${transfer && d.attempt === 1 && d.decision === "carry" ? "保留原动作块" : action[d.decision]}</strong></button>`).join("")
      : `<span>${running(job) ? "等待短抬升后的腕部观测" : "本回合没有记录到夹取判断"}</span>`));
}
$("decisions").onclick = (event) => {
  const button = event.target.closest("button[data-step]");
  if (!button || button.disabled) return;
  video.pause();
  video.currentTime = (Number(button.dataset.step) + 0.5) / 25;
};
function monitor(j) {
  const p = j?.progress || {},
    rs = j?.results || [],
    live = running(j),
    dl = downloading(j);
  const base = j ? "api/jobs/" + j.id + "/" : "";
  const options = rs.map((r, i) => option(i + 1, "回合 " + (i + 1) + (r.success ? " ✓" : " ×"))).join("");
  updateHtml("episode", (live ? option("live", "实时画面") : "") + options);
  const ep = live && $("episode").value === "live" ? 0 : +$("episode").value;
  decisions(j, ep);
  const link = ep ? base + ep + ".mp4" : p.frame ? base + "live.jpg" : "";
  if (mediaKey !== link) {
    video.pause();
    $("restore").onclick();
    mediaKey = link;
    frameKey = null;
    $("live").removeAttribute("src");
    video.removeAttribute("src");
    if (ep) {
      video.src = link;
      $("save").href = link;
      $("save").download = j.task + "-" + j.policy + "-" + ep + ".mp4";
    }
    video.load();
  }
  if (link && !ep) preview(link + "?t=" + p.frame);
  $("live").hidden = !link || !!ep;
  video.hidden = !ep;
  $("cameras").hidden = !link;
  $("splash").hidden = !!link;
  document.querySelector(".controls").hidden = !ep && !(live && rs.length);
  for (const id of ["play", "seek", "speed", "save", "duration", "position"]) $(id).hidden = !ep;
  $("log").disabled = !j;
  $("timeline").hidden = !(live && link && !ep);
  if (!$("timeline").hidden) {
    const ratio = (rs.length + (p.limit ? p.step / p.limit : 0)) / j.episodes;
    $("timeline").innerHTML =
      `<div style="width:${Math.min(100, ratio * 100)}%"></div><span>回合 ${p.episode} / ${j.episodes}</span><span class="grow"></span><span>${p.step} ${p.unit} ${p.limit ? " / " + p.limit : ""}</span>`;
  }
  $("title").textContent = j ? (dl ? "权重下载 · " + nameOf(j.policy) : j.task) : "仿真监视器";
  $("state").innerHTML = j ? badge(j) : "";
  if (!link) {
    const title = !j ? "等待启动测评" : live ? p.stage : dl && j.weights ? "权重已就绪" : states[j.state];
    const detail =
      p.total && (!j?.weights || dl)
        ? `<progress max="${p.total}" value="${p.received}"></progress><small>${bytes(p.received)} / ${bytes(p.total)} · ${((p.received / p.total) * 100).toFixed(1)}%</small><small>${esc(p.file?.split("/").pop() || "")}</small>`
        : live
          ? "<progress></progress><small>初始化可能需要几分钟，可查看实时日志</small>"
          : "";
    const message = !j
      ? "选择任务和策略后，三路相机画面将在此显示"
      : live
        ? ""
        : j.weights && dl
          ? "已保存至 " + j.weights.path
          : "请打开日志查看详情";
    updateHtml(
      "splash",
      icon(dl || p.total ? "download" : "monitor", 40) +
        "<b>" +
        esc(title) +
        "</b>" +
        detail +
        "<small>" +
        esc(message) +
        "</small>" +
        (!live && dl ? '<button id="backModel">返回策略详情 ' + icon("arrow") + "</button>" : ""),
    );
    if ($("backModel"))
      $("backModel").onclick = async () => {
        libTask = j.task;
        libSeed = j.seed;
        libSeedExplicit = true;
        if (dojo()) {
          cfg.task = j.task;
          cfg.seed = j.seed;
          cfg.episodes = Math.min(cfg.episodes, bench().maxEpisodes[j.task]);
        }
        show("library");
        await loadModels();
        const p = modelFor(j.policy);
        if (p) details(p);
      };
  }
  updateHtml(
    "meta",
    j
      ? `<b>${esc(j.benchmark)}</b> / ${esc(nameOf(j.policy))} / Seed ${j.seed} <span>#${j.id.slice(0, 8)}</span><button id="report" class="bare">${icon("chart", 15)} 详情</button><button id="json" class="bare" title="导出当前记录">${icon("download", 15)} JSON</button>`
      : "",
  );
  if ($("report")) $("report").onclick = () => reportRun(j);
  if ($("json")) $("json").onclick = () => exportData(j, j.id);
  const duration = j && j.created && (live || j.ended) ? clock((j.ended || Date.now() / 1000) - j.created) : "—";
  const score = rs.length ? ((rs.reduce((sum, r) => sum + r.score, 0) * 100) / rs.length).toFixed(1) : "—";
  const steps = ep ? (rs[ep - 1]?.steps ?? rs[ep - 1]?.frames) : p.step;
  const amount = dl
    ? metric("download", "已处理", bytes(p.received || 0), 2) +
      metric("box", "文件数", j.weights?.files ?? "—", 0) +
      metric("check", "校验", j.weights ? "通过" : "—", 1)
    : metric("twin", "完成回合", rs.length + "<small> / " + (j?.episodes || "—") + "</small>", 2) +
      metric("target", "成功率", pct(rs), 0) +
      metric("chart", "平均得分", score, 1);
  updateHtml("metrics", amount + metric("time", "运行耗时", duration, 3));
  $("stepInfo").textContent = ep
    ? "回放 · " + (steps ?? "—") + " " + (p.unit || "动作")
    : live && link
      ? "实时画面"
      : "";
  if (ep) {
    const r = rs[ep - 1];
    const result = r.success ? "成功" : "未成功";
    const title = "回合 " + ep + " · " + result + " · 得分 " + (r.score * 100).toFixed(1);
    $("episode").title = title;
    $("stepInfo").title = title;
  }
}
async function logTail() {
  const id = logJob;
  if (!id) return;
  try {
    const s = await api("jobs/" + id + "/logs");
    const el = $("tail");
    if (!el || id !== logJob) return;
    const bottom = el.scrollHeight - el.scrollTop - el.clientHeight < 35;
    el.textContent = s || "等待日志…";
    if (bottom) el.scrollTop = el.scrollHeight;
  } catch (e) {
    toast(e.message);
  }
}
$("log").onclick = () => {
  logJob = current;
  modal("运行日志　#" + current.slice(0, 8), '<pre id="tail"></pre>', true);
  logTail();
};
async function telemetry() {
  try {
    const g = await api("gpu");
    $("gpu").innerHTML =
      icon("gpu", 18) +
      " GPU " +
      esc(catalog.gpu) +
      (g
        ? " <b>" +
          esc(g.name.replace("NVIDIA ", "")) +
          "</b> " +
          g.load +
          '% <span style="--usage:' +
          (100 * g.used) / g.total +
          '%"></span>'
        : "");
    $("gpu").title = g
      ? "显存 " + (g.used / 1024).toFixed(1) + " / " + (g.total / 1024).toFixed(1) + " GiB"
      : "GPU 状态不可用";
  } catch {}
}
async function poll() {
  const v = version;
  try {
    if (!catalog) {
      catalog = await api("catalog");
      $("count").textContent = catalog.count;
      telemetry();
      setInterval(telemetry, 6000);
    }
    const list = await api("jobs");
    if (v !== version) return;
    const last = active();
    jobs = list;
    online = true;
    $("net").className = "online";
    $("net").textContent = "已连接";
    if (!cfg) {
      const firstPage = ["library", "history"].includes(current) ? current : "desk";
      const initial = job() || active() || jobs.find((j) => !downloading(j) && j.results.length) || jobs[0];
      current = initial?.id;
      if (
        initial &&
        (!downloading(initial) || catalog.benchmarks.RoboDojo.tasks[initial.task]?.includes(initial.policy))
      )
        configure(initial.benchmark, initial);
      else configure();
      document.querySelector("main").hidden = false;
      show(firstPage);
    }
    if (last && !last.weights && jobs.find((j) => j.id === last.id && j.weights && running(j))) loadModels();
    if (last && !running(jobs.find((j) => j.id === last.id))) {
      toast(nameOf(last.policy) + " · " + (states[jobs.find((j) => j.id === last.id)?.state] || "已结束"));
      loadModels();
    }
    renderJobs();
    if (logJob) logTail();
  } catch (e) {
    online = false;
    $("net").className = "offline";
    $("net").textContent = "正在重连";
    if (cfg) updateButton();
    console.error(e);
  } finally {
    setTimeout(poll, active() && page === "desk" && !document.hidden ? 500 : 2600);
  }
}
poll();

window.addEventListener("hashchange", () => {
  if (!cfg) return;
  const key = location.hash.slice(1);
  const match = jobs.find((j) => j.id === key);
  closeDialog();
  if (match) selectJob(match);
  else show(["history", "library"].includes(key) ? key : "desk");
});
