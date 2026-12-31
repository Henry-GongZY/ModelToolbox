// ModelToolbox frontend — the vendored official Netron viewer is the only
// graph renderer (browse = one instance, compare = two side-by-side
// instances). PyTorch module hierarchies render as a native HTML tree.
// Canvas-first interaction: welcome card, ⌘K palette, context menus,
// floating layer panel, status bar.
import { apiPost, apiGet, apiDownload } from "./api.js";
import { initBridge, netronApplyHeat, netronApplyDiffTint, netronFocusId,
         netronFocusByName, netronHideChrome, netronWireFollow,
         netronWireShortcuts, netronSetConsistentOpacity } from "./mtbx-bridge.js";

const $ = (id) => document.getElementById(id);

const state = {
  mode: "browse", // browse | compare | pytorch
  browse: {
    modelId: null, ir: null, meta: null, profileId: null, mapped: null,
    profileSummary: null, opByNode: {},
    heatOn: false, heatMode: "duration",
  },
  compare: {
    diffId: null, diff: null, match: null, folding: null,
    aModelId: null, bModelId: null, nodesA: {}, nodesB: {},
    navIdx: -1, mappedA: null, mappedB: null, nameA: "", nameB: "",
    profileIdA: null, profileIdB: null, profileSummaryA: null, profileSummaryB: null,
    opByNodeA: {}, opByNodeB: {}, heatOn: false, heatMode: "duration",
    foldedGroups: new Set(), highlightedGroupId: null,
    useNetronCompare: true, diffMode: true, diffTint: true, syncView: true,
    consistentOpacity: 0.25,
  },
  pytorch: { result: null, view: "overview", selected: null },
  pendingCompare: { a: null, b: null },
  layerPanelClosed: false,
  navList: [],
  profileSide: "a",
};

// ---------- init the Netron bridge with app dependencies ----------
const DIFF_TINT = {
  added: "#1f6f43", removed: "#8f2f2f", op_changed: "#8f4a2f",
  attr_changed: "#7d5a2f", shape_changed: "#7d2f5a", dtype_changed: "#5a2f7d",
  param_changed: "#2f5a7d", connection_changed: "#4a4a2f", ambiguous: "#8a6d1f",
};

initBridge({
  $,
  state,
  getLayer,
  DIFF_TINT,
  toast,
  setStatusText,
  findPartner,
  openPalette,
  closeModals: () => {
    closeCtxMenu();
    $("dlg-compare").classList.add("hidden");
    closePalette();
  },
  openContextMenu: (x, y) => {
    openCtxMenu(x, y, state.mode === "pytorch" ? pytorchMenuItems() : canvasMenuItems());
  },
  closeContextMenu: closeCtxMenu,
  getCompareHeatMaps: computeCompareHeatMaps,
});

// ---------- tiny helpers ----------
function toast(msg, ms = 2600) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.add("hidden"), ms);
}
function setStatusText(msg, cls = "") {
  $("sb-left").textContent = msg;
  $("sb-left").style.color = cls === "err" ? "var(--removed)" : cls === "ok" ? "var(--added)" : "";
}
function setStatus(el, msg, cls = "") {
  el.textContent = msg || "";
  el.className = "status " + cls;
}
function esc(v) {
  return String(v == null ? "" : v)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function kvTable(pairs) {
  return `<table>${pairs.filter((p) => p[1] !== undefined && p[1] !== null && p[1] !== "")
    .map(([k, v]) => `<tr><td>${esc(k)}</td><td>${typeof v === "object" ? "<code>" + esc(JSON.stringify(v)) + "</code>" : esc(v)}</td></tr>`).join("")}</table>`;
}
function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",", 2)[1]);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}
function openProps() { $("props").classList.remove("hidden"); }
$("props-close").addEventListener("click", () => $("props").classList.add("hidden"));

const DIFF_BADGE = {
  added: "A", removed: "D", op_changed: "M", attr_changed: "M",
  shape_changed: "S", dtype_changed: "T", param_changed: "P",
  connection_changed: "C", ambiguous: "?",
};
const HEAT_COLORS = ["#31567e", "#2f7fb5", "#2f9e6e", "#c9a227", "#c94f43"];
function heatColor(v, min, max) {
  if (v == null || max == null || max <= min) return HEAT_COLORS[2];
  const t = Math.min(Math.max((v - min) / (max - min || 1), 0), 1);
  return HEAT_COLORS[Math.min(Math.floor(t * 5), 4)];
}
function fmtShape(vi) {
  if (!vi) return "";
  const shp = vi.shape === null ? "?" : JSON.stringify(vi.shape).replace(/null/g, "?");
  return `${vi.dtype || "?"} ${shp}`;
}

// ---------- mode & welcome ----------
function hasContent() {
  return state.mode === "compare" ? !!state.compare.diffId
    : state.mode === "pytorch" ? !!(state.pytorch.result && state.pytorch.result.ok)
    : !!state.browse.modelId;
}
function refreshWelcome() {
  const show = !hasContent() && state.mode !== "pytorch";
  $("welcome").classList.toggle("hidden", !show);
  $("statusbar").style.visibility = show ? "hidden" : "visible";
  $("layer-panel").classList.toggle("hidden", show || state.layerPanelClosed);
}
function setMode(mode) {
  state.mode = mode;
  $("view-graph").classList.toggle("hidden", mode === "pytorch");
  $("view-pytorch").classList.toggle("hidden", mode !== "pytorch");
  $("single-wrap").classList.toggle("hidden", mode !== "browse");
  $("dual-wrap").classList.toggle("hidden", mode !== "compare");
  $("compare-header").classList.toggle("hidden", mode !== "compare");
  $("diff-nav").classList.toggle("hidden", !(mode === "compare" && state.compare.diffMode));
  if (mode === "compare") setLayer("layer-diff", true);
  if (mode === "browse" && state.browse.modelId) applyBrowseNetronView();
  updateProfileBtn();
  $("sb-right").textContent =
    mode === "compare" ? `对比 · A ${state.compare.nameA} ⇄ B ${state.compare.nameB}`
    : mode === "pytorch" ? "PyTorch 层级"
    : state.browse.meta ? `${state.browse.meta.name} · ${state.browse.meta.node_count} 节点`
    : "";
  refreshWelcome();
  refreshLayerPanel();
  refreshLayers();
}

// ---------- diff helpers ----------
function diffByNode(side) {
  const m = {};
  if (!state.compare.diff) return m;
  for (const nd of state.compare.diff.node_diffs) {
    const id = side === "a" ? nd.a_node_id : nd.b_node_id;
    if (id) m[id] = nd;
  }
  return m;
}
function findPartner(side, nodeId) {
  const match = state.compare.match;
  if (!match) return null;
  for (const pair of match.matches) {
    if (side === "a" && pair.a_node_id === nodeId) return pair.b_node_id;
    if (side === "b" && pair.b_node_id === nodeId) return pair.a_node_id;
  }
  return null;
}

// ---------- model loading (browse = official Netron viewer) ----------
function applyBrowseNetronView() {
  const mid = state.browse.modelId;
  const f = $("netron-frame");
  if (!mid || !f) return;
  const url = "/netron/?model=" + mid;
  if (!f.src || !f.src.endsWith(url)) f.src = url;
  netronWireShortcuts("netron-frame");
}

async function openModelFile(file) {
  if (!file) return;
  setStatusText(`加载 ${file.name}…`);
  try {
    const b64 = await fileToBase64(file);
    const t0 = performance.now();
    const res = await apiPost("/api/model/upload", { name: file.name, data_base64: b64 });
    const ms = Math.round(performance.now() - t0);
    state.browse = {
      modelId: res.model_id, ir: res.ir, meta: res.meta, profileId: null, mapped: null,
      profileSummary: null, opByNode: {},
      heatOn: false, heatMode: "duration",
    };
    setMode("browse");
    setStatusText(`${res.meta.name} — ${res.meta.node_count} 节点 / ${res.meta.edge_count} 边 (${ms}ms)`);
    if ((res.meta.warnings || []).length) {
      toast(`⚠ ${res.meta.warnings.length} 条解析警告（详见模型属性）`, 3400);
      showModelProps();
    }
  } catch (e) {
    setStatusText(`加载失败: ${e.message}`, "err");
    toast(`加载失败: ${e.message}`);
  }
}

function showModelProps() {
  const meta = state.browse.meta;
  if (!meta) return;
  openProps();
  $("props-title").textContent = "模型属性";
  $("props-body").innerHTML = kvTable([
    ["名称", meta.name], ["producer", meta.producer || "—"],
    ["opset", JSON.stringify(meta.opsets)],
    ["节点/边", `${meta.node_count} / ${meta.edge_count}`],
    ["参数量", meta.param_count],
    ["文件大小", `${(meta.file_size_bytes / 1024).toFixed(1)} KB`],
    ["输入", meta.inputs.map((v) => `${v.name}${v.shape ? JSON.stringify(v.shape) : " (未知)"}`).join(", ")],
    ["输出", meta.outputs.map((v) => `${v.name}${v.shape ? JSON.stringify(v.shape) : " (未知)"}`).join(", ")],
    ["指纹", meta.fingerprints.content ? meta.fingerprints.content.slice(0, 20) + "…" : "—"],
  ]) + ((meta.warnings || []).length
    ? "<h4>警告</h4>" + meta.warnings.map((w) => `<p style="margin:3px 0;color:var(--ambiguous)">${esc(w)}</p>`).join("")
    : "");
}

function updateProfileBtn() {
  const btn = $("profile-summary-btn");
  if (!btn) return;
  const hasCmpProf = state.mode === "compare" && !!(state.compare.mappedA || state.compare.mappedB);
  btn.classList.toggle("hidden", !hasCmpProf);
}

async function openProfileFile(file, target) {
  try {
    const b64 = await fileToBase64(file);
    let res;
    if (target === "browse") {
      if (!state.browse.modelId) { toast("请先打开模型"); return; }
      res = await apiPost("/api/profile/upload", { name: file.name, data_base64: b64, model_id: state.browse.modelId });
      state.browse.profileId = res.profile_id;
      state.browse.mapped = res.mapped;
      state.browse.profileSummary = res.summary || null;
      state.browse.opByNode = res.op_by_node || {};
      setLayer("layer-heat", true);
    } else {
      const modelId = target === "a" ? state.compare.aModelId : state.compare.bModelId;
      if (!modelId) { toast("请先完成模型对比"); return; }
      res = await apiPost("/api/profile/upload", { name: file.name, data_base64: b64, model_id: modelId });
      if (target === "a") {
        state.compare.profileIdA = res.profile_id;
        state.compare.mappedA = res.mapped;
        state.compare.profileSummaryA = res.summary || null;
        state.compare.opByNodeA = res.op_by_node || {};
      } else {
        state.compare.profileIdB = res.profile_id;
        state.compare.mappedB = res.mapped;
        state.compare.profileSummaryB = res.summary || null;
        state.compare.opByNodeB = res.op_by_node || {};
      }
      state.profileSide = target;
      setLayer("layer-cmp-heat", true);
    }
    updateProfileBtn();
    refreshLayerPanel();
    refreshLayers();
    const note = `${file.name}: ${Object.keys(res.mapped.per_node).length} 映射 / ${res.mapped.unmapped.length} 未映射` +
      (res.mapped.model_fingerprint_matched === false ? " · ⚠ 指纹不匹配" : "");
    toast(note, 3400);
    setStatusText(note, res.mapped.model_fingerprint_matched === false ? "err" : "ok");
  } catch (e) {
    toast(`profile 导入失败: ${e.message}`);
  }
}

// ---------- compare ----------
function openCompareDialog() {
  $("dlg-compare").classList.remove("hidden");
  state.pendingCompare = { a: null, b: null };
  $("pick-a-name").textContent = "未选择";
  $("pick-b-name").textContent = "未选择";
  setStatus($("cmp-status"), "");
}
let pickTarget = null;
$("pick-a").addEventListener("click", () => { pickTarget = "a"; $("file-open-b").click(); });
$("pick-b").addEventListener("click", () => { pickTarget = "b"; $("file-open-b").click(); });
$("file-open-b").addEventListener("change", (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (!f || !pickTarget) return;
  state.pendingCompare[pickTarget] = f;
  $(`pick-${pickTarget}-name`).textContent = f.name;
});
$("cmp-cancel").addEventListener("click", () => $("dlg-compare").classList.add("hidden"));
$("cmp-run").addEventListener("click", runCompare);
$("w-compare").addEventListener("click", openCompareDialog);

async function runCompare() {
  const fa = state.pendingCompare.a;
  const fb = state.pendingCompare.b;
  if (!fa || !fb) { setStatus($("cmp-status"), "请先选择两个模型文件", "err"); return; }
  setStatus($("cmp-status"), "解析与匹配中…");
  try {
    const t0 = performance.now();
    const b64a = await fileToBase64(fa);
    const b64b = await fileToBase64(fb);
    const res = await apiPost("/api/diff", {
      name_a: fa.name, data_a: b64a, name_b: fb.name, data_b: b64b,
      min_group_size: parseInt($("cmp-min-size").value || "3", 10),
      min_confidence: parseFloat($("cmp-min-conf").value || "0.9"),
    });
    const ms = Math.round(performance.now() - t0);
    $("dlg-compare").classList.add("hidden");
    applyDiffResult(res, ms, fa.name, fb.name);
  } catch (e) {
    setStatus($("cmp-status"), `对比失败: ${e.message}`, "err");
  }
}

function applyDiffResult(res, ms, nameA, nameB) {
  Object.assign(state.compare, {
    diffId: res.diff_id, diff: res.diff, match: res.match,
    folding: res.folding,
    aModelId: res.a_model_id, bModelId: res.b_model_id,
    nodesA: res.nodes_a || {}, nodesB: res.nodes_b || {},
    mappedA: null, mappedB: null, nameA, nameB,
    profileIdA: null, profileIdB: null, profileSummaryA: null, profileSummaryB: null,
    opByNodeA: {}, opByNodeB: {}, heatOn: false,
    foldedGroups: new Set(), highlightedGroupId: null,
    navIdx: -1, useNetronCompare: true, diffMode: true, diffTint: true,
  });
  state.detailCache = { a: {}, b: {} };
  $("cmp-head-a").innerHTML = `A: <span>${esc(nameA)}</span>`;
  $("cmp-head-b").innerHTML = `B: <span>${esc(nameB)}</span>`;
  setMode("compare");
  updateProfileBtn();
  applyCompareNetronViews();
  renderDiffSummary();
  $("props").classList.add("hidden"); // summary starts collapsed
  const sum = res.match.summary;
  setStatusText(`匹配 ${sum.matched_count} · 歧义 ${sum.ambiguous_count} · A独有 ${sum.unmatched_a_count} · B独有 ${sum.unmatched_b_count} (${ms}ms)`);
}

// ---------- compare Netron views ----------
function applyCompareNetronViews() {
  const cmp = state.compare;
  if (!cmp.aModelId || !cmp.bModelId) return;
  const fa = $("netron-frame-a"), fb = $("netron-frame-b");
  const urlA = "/netron/?model=" + cmp.aModelId;
  const urlB = "/netron/?model=" + cmp.bModelId;
  if (!fa.src.endsWith(urlA)) fa.src = urlA;
  if (!fb.src.endsWith(urlB)) fb.src = urlB;
  fa.classList.remove("hidden"); fb.classList.remove("hidden");
  netronHideChrome("netron-frame-a");
  netronHideChrome("netron-frame-b");
  netronWireFollow("netron-frame-a", "a");
  netronWireFollow("netron-frame-b", "b");
  netronWireShortcuts("netron-frame-a");
  netronWireShortcuts("netron-frame-b");
  netronApplyDiffTint();
  netronSetConsistentOpacity(cmp.consistentOpacity);
}

// ---------- drag & drop ----------
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  if (e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files")) {
    dragDepth++;
    $("drop-overlay").classList.remove("hidden");
  }
});
window.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) $("drop-overlay").classList.add("hidden");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  $("drop-overlay").classList.add("hidden");
  const files = [...(e.dataTransfer.files || [])];
  const onnx = files.filter((f) => /\.(onnx|bin)$/i.test(f.name));
  const prof = files.filter((f) => /\.(json|csv|txt)$/i.test(f.name));
  if (onnx.length >= 2) {
    await runCompareWithFiles(onnx[0], onnx[1]);
    return;
  }
  if (onnx.length === 1) { await openModelFile(onnx[0]); return; }
  if (prof.length === 1) {
    const target = state.mode === "compare" ? "a" : "browse";
    await openProfileFile(prof[0], target);
    return;
  }
  if (prof.length >= 2 && state.mode === "compare") {
    await openProfileFile(prof[0], "a");
    await openProfileFile(prof[1], "b");
    return;
  }
  if (files.length) toast("无法识别的文件类型");
});

async function runCompareWithFiles(fa, fb) {
  $("dlg-compare").classList.remove("hidden");
  state.pendingCompare = { a: fa, b: fb };
  $("pick-a-name").textContent = fa.name;
  $("pick-b-name").textContent = fb.name;
  setStatus($("cmp-status"), "解析与匹配中…");
  try {
    const t0 = performance.now();
    const b64a = await fileToBase64(fa);
    const b64b = await fileToBase64(fb);
    const res = await apiPost("/api/diff", {
      name_a: fa.name, data_a: b64a, name_b: fb.name, data_b: b64b,
      min_group_size: parseInt($("cmp-min-size").value || "3", 10),
      min_confidence: parseFloat($("cmp-min-conf").value || "0.9"),
    });
    const ms = Math.round(performance.now() - t0);
    $("dlg-compare").classList.add("hidden");
    applyDiffResult(res, ms, fa.name, fb.name);
  } catch (e) {
    setStatus($("cmp-status"), `对比失败: ${e.message}`, "err");
  }
}

// ---------- diff UI ----------
function renderDiffDetail(nd) {
  const el = $("diff-detail");
  if (!el) return;
  if (!nd) { el.innerHTML = ""; return; }
  const changesHtml = (nd.changes || []).length
    ? "<h4>字段变化</h4><table>" + nd.changes.map((c) =>
      `<tr><td>${esc(c.field)}</td><td><code>${esc(JSON.stringify(c.before))}</code> → <code>${esc(JSON.stringify(c.after))}</code></td></tr>`
    ).join("") + "</table>"
    : "";
  const evHtml = (nd.evidence || []).length
    ? "<h4>匹配依据</h4><p>" + nd.evidence.map((ev) => esc(ev)).join("<br>") + "</p>"
    : "";
  el.innerHTML =
    `<h4>差异详情</h4>` +
    kvTable([
      ["类型", `${DIFF_BADGE[nd.kind] || "M"} ${nd.kind}`],
      ["A", nd.a_display || "—"],
      ["B", nd.b_display || "—"],
      ["置信度", nd.confidence != null ? nd.confidence.toFixed(2) : "—"],
      ["说明", nd.explanation || "—"],
    ]) + changesHtml + evHtml;
}

function renderGroupDetail(g) {
  const el = $("diff-detail");
  if (!el || !g) return;
  el.innerHTML =
    `<h4>公共子图组详情 (${esc(g.group_id)})</h4>` +
    kvTable([
      ["标签", g.label],
      ["节点数", `${(g.node_ids_a || []).length} (A) / ${(g.node_ids_b || []).length} (B)`],
      ["内部边数", g.internal_edge_count],
      ["置信度", g.confidence != null ? Number(g.confidence).toFixed(2) : "—"],
      ["A 边界输入", ((g.boundary_inputs && g.boundary_inputs.a) || []).join(", ") || "—"],
      ["A 边界输出", ((g.boundary_outputs && g.boundary_outputs.a) || []).join(", ") || "—"],
      ["B 边界输入", ((g.boundary_inputs && g.boundary_inputs.b) || []).join(", ") || "—"],
      ["B 边界输出", ((g.boundary_outputs && g.boundary_outputs.b) || []).join(", ") || "—"],
      ["摘要", g.summary || "—"],
    ]);
}

function renderDiffSummary() {
  if (!state.compare.diffMode) { $("props").classList.add("hidden"); return; }
  const d = state.compare.diff;
  const sum = d.summary;
  const rows = [["相同", sum.unchanged], ["新增(B)", sum.added], ["删除(A)", sum.removed],
    ["算子", sum.op_changed], ["属性", sum.attr_changed], ["shape", sum.shape_changed],
    ["dtype", sum.dtype_changed], ["参数", sum.param_changed], ["连接", sum.connection_changed],
    ["新增边", sum.edge_added], ["删除边", sum.edge_removed],
    ["歧义", sum.ambiguous]].filter((r) => r[1]);
  const interesting = d.node_diffs.filter((nd) => nd.kind !== "unchanged");
  state.navList = interesting;
  const groups = (state.compare.folding && state.compare.folding.groups) || [];
  const foldedSet = state.compare.foldedGroups instanceof Set ? state.compare.foldedGroups : new Set();
  const foldHtml = groups.length
    ? `<h4>公共子图组 (${groups.length})</h4>` + groups.map((g) => {
        const checked = foldedSet.has(g.group_id) ? "checked" : "";
        const hlCls = state.compare.highlightedGroupId === g.group_id ? " hl" : "";
        return `<div class="fold-row${hlCls}" data-gid="${esc(g.group_id)}">
          <input type="checkbox" data-fold-gid="${esc(g.group_id)}" ${checked} title="折叠/淡出此公共子图">
          <span class="fold-label" data-hl-gid="${esc(g.group_id)}">
            <b>${esc(g.group_id)}</b>: ${esc(g.label)}
            <span class="fold-meta">${(g.node_ids_a || []).length} 节点 · 置信度 ${Number(g.confidence).toFixed(2)}</span>
          </span>
        </div>`;
      }).join("")
    : "";
  $("props-title").textContent = "差异摘要";
  $("props-body").innerHTML =
    kvTable(rows) + `<p>${d.topology_identical ? "拓扑指纹一致" : "拓扑指纹不一致"}</p>` +
    `<div id="diff-detail"></div>` +
    foldHtml +
    (interesting.length
      ? "<h4>差异列表</h4><table>" + interesting.map((nd, i) =>
        `<tr style="cursor:pointer" data-i="${i}"><td>${DIFF_BADGE[nd.kind] || "M"} ${esc(nd.kind)}</td><td>${esc(nd.a_display || nd.b_display)}</td></tr>`).join("") + "</table>"
      : "<p>无结构差异 🎉</p>");
  $("props-body").querySelectorAll("tr[data-i]").forEach((el) =>
    el.addEventListener("click", () => gotoDiff(parseInt(el.dataset.i, 10))));
  $("props-body").querySelectorAll("input[data-fold-gid]").forEach((chk) => {
    chk.addEventListener("change", () => {
      const gid = chk.dataset.foldGid;
      if (!(state.compare.foldedGroups instanceof Set)) state.compare.foldedGroups = new Set();
      if (chk.checked) state.compare.foldedGroups.add(gid);
      else state.compare.foldedGroups.delete(gid);
      netronApplyDiffTint();
      setStatusText(`公共子图组 ${gid} ${chk.checked ? "已折叠淡出" : "已展开恢复"}`);
    });
  });
  $("props-body").querySelectorAll("[data-hl-gid]").forEach((lbl) => {
    lbl.addEventListener("click", () => {
      const gid = lbl.dataset.hlGid;
      const grp = groups.find((x) => x.group_id === gid);
      if (!grp) return;
      if (state.compare.highlightedGroupId === gid) {
        state.compare.highlightedGroupId = null;
        netronApplyDiffTint();
        renderDiffSummary();
        return;
      }
      state.compare.highlightedGroupId = gid;
      netronApplyDiffTint();
      renderDiffSummary();
      renderGroupDetail(grp);
      if (grp.node_ids_a && grp.node_ids_a[0]) netronFocusId("netron-frame-a", grp.node_ids_a[0], true);
      if (grp.node_ids_b && grp.node_ids_b[0]) netronFocusId("netron-frame-b", grp.node_ids_b[0], true);
    });
  });
  if (state.compare.highlightedGroupId) {
    const grp = groups.find((x) => x.group_id === state.compare.highlightedGroupId);
    if (grp) renderGroupDetail(grp);
  } else if (state.compare.navIdx >= 0 && state.compare.navIdx < interesting.length) {
    highlightDiffRow(state.compare.navIdx);
    renderDiffDetail(interesting[state.compare.navIdx]);
    $("diff-nav-pos").textContent = `${state.compare.navIdx + 1}/${interesting.length}`;
  } else {
    $("diff-nav-pos").textContent = `0/${interesting.length}`;
  }
}

function highlightDiffRow(idx) {
  $("props-body").querySelectorAll("tr[data-i]").forEach((tr) => {
    tr.style.background = parseInt(tr.dataset.i, 10) === idx ? "var(--hover)" : "";
  });
}

function gotoDiff(i) {
  const list = state.navList || [];
  if (!list.length) return;
  state.compare.highlightedGroupId = null;
  state.compare.navIdx = ((i % list.length) + list.length) % list.length;
  const nd = list[state.compare.navIdx];
  $("diff-nav-pos").textContent = `${state.compare.navIdx + 1}/${list.length}`;
  highlightDiffRow(state.compare.navIdx);
  renderDiffDetail(nd);
  if (nd.a_node_id) netronFocusId("netron-frame-a", nd.a_node_id, true);
  if (nd.b_node_id) netronFocusId("netron-frame-b", nd.b_node_id, true);
}
$("diff-summary-btn").addEventListener("click", () => {
  if (!state.compare.diffMode) { toast("请先开启 Diff 模式"); return; }
  const p = $("props");
  if (p.classList.contains("hidden") || $("props-title").textContent !== "差异摘要") {
    renderDiffSummary();
    openProps();
  } else {
    p.classList.add("hidden");
  }
});
$("profile-summary-btn").addEventListener("click", () => {
  const p = $("props");
  if (p.classList.contains("hidden") || $("props-title").textContent !== "Profile 热点与追溯") {
    showProfileProps();
  } else {
    p.classList.add("hidden");
  }
});
$("diff-prev").addEventListener("click", () => gotoDiff((state.compare.navIdx === -1 ? 0 : state.compare.navIdx) - 1));
$("diff-next").addEventListener("click", () => gotoDiff(state.compare.navIdx + 1));

// ---------- layers & heat ----------
function getLayer(id) {
  if (id === "layer-heat") return !!state.browse.heatOn;
  if (id === "layer-cmp-heat") return !!state.compare.heatOn;
  if (id === "heat-mode") {
    return (state.mode === "compare" ? state.compare.heatMode : state.browse.heatMode) || "duration";
  }
  if (id === "layer-diff") return !!state.compare.diffTint;
  if (id === "sync-view") return !!state.compare.syncView;
  if (id === "layer-diff-mode") return !!state.compare.diffMode;
  const el = $(id);
  return el ? el.checked : false;
}
function setLayer(id, val) {
  if (id === "layer-heat") state.browse.heatOn = !!val;
  else if (id === "layer-cmp-heat") state.compare.heatOn = !!val;
  else if (id === "heat-mode") {
    if (state.mode === "compare") state.compare.heatMode = String(val || "duration");
    else state.browse.heatMode = String(val || "duration");
  }
  else if (id === "layer-diff") state.compare.diffTint = !!val;
  else if (id === "sync-view") state.compare.syncView = !!val;
  else if (id === "layer-diff-mode") state.compare.diffMode = !!val;
  const el = $(id);
  if (!el) return;
  if (el.tagName === "SELECT") el.value = String(val);
  else el.checked = !!val;
}

function heatStyles(mapped, mode) {
  if (!mapped) return {};
  const vals = Object.values(mapped.per_node).map((p) => (mode === "share" ? p.share : p.duration_us));
  if (!vals.length) return {};
  const min = Math.min(...vals), max = Math.max(...vals);
  const out = {};
  for (const [nid, p] of Object.entries(mapped.per_node)) {
    out[nid] = heatColor(mode === "share" ? p.share : p.duration_us, min, max);
  }
  $("heat-min").textContent = mode === "share" ? `${(min * 100).toFixed(1)}%` : `${min.toFixed(0)}us`;
  $("heat-max").textContent = mode === "share" ? `${(max * 100).toFixed(1)}%` : `${max.toFixed(0)}us`;
  return out;
}

function computeCompareHeatMaps() {
  if (!state.compare.heatOn) return { a: {}, b: {} };
  const mode = state.compare.heatMode || "duration";
  const ma = state.compare.mappedA, mb = state.compare.mappedB;
  const vals = [];
  for (const m of [ma, mb]) {
    if (!m || !m.per_node) continue;
    for (const p of Object.values(m.per_node)) {
      vals.push(mode === "share" ? p.share : p.duration_us);
    }
  }
  if (!vals.length) return { a: {}, b: {} };
  const min = Math.min(...vals), max = Math.max(...vals);
  const minEl = $("heat-min"), maxEl = $("heat-max");
  if (minEl) minEl.textContent = mode === "share" ? `${(min * 100).toFixed(1)}%` : `${min.toFixed(0)}us`;
  if (maxEl) maxEl.textContent = mode === "share" ? `${(max * 100).toFixed(1)}%` : `${max.toFixed(0)}us`;
  const colorize = (m) => {
    const out = {};
    if (!m || !m.per_node) return out;
    for (const [nid, p] of Object.entries(m.per_node)) {
      out[nid] = heatColor(mode === "share" ? p.share : p.duration_us, min, max);
    }
    return out;
  };
  return { a: colorize(ma), b: colorize(mb) };
}

function refreshLayers() {
  const heatMode = getLayer("heat-mode") || "duration";
  if (state.mode === "browse") {
    if (!state.browse.ir || !state.browse.modelId) { netronApplyHeat({}); return; }
    const heat = getLayer("layer-heat") ? heatStyles(state.browse.mapped, heatMode) : {};
    netronApplyHeat(heat);
  } else if (state.mode === "compare") {
    netronApplyDiffTint();
  }
}

// ---------- profile hotspots & traceability drawer ----------
function classifyUnmapped(u) {
  const r = String(u.reason || "");
  if (r.includes("fused")) return { cls: "fused", label: "融合" };
  if (r.startsWith("ambiguous")) return { cls: "ambiguous", label: "歧义" };
  return { cls: "unmapped", label: "未映射" };
}

function renderProfileSection(mapped, summary, opByNode, sideTag) {
  if (!mapped) return "<p>该侧尚未导入 Profile。</p>";
  const fpStatus = mapped.model_fingerprint_matched === true ? "匹配"
    : mapped.model_fingerprint_matched === false ? "⚠ 不匹配"
    : "未提供";
  const mappedCount = Object.keys(mapped.per_node || {}).length;
  const unmappedList = mapped.unmapped || [];
  const headKv = kvTable([
    ["设备", (summary && summary.device) || "—"],
    ["已映射 / 未映射", `${mappedCount} / ${unmappedList.length}`],
    ["覆盖率", `${((mapped.coverage || 0) * 100).toFixed(1)}%`],
    ["已映射总耗时", `${(mapped.total_mapped_us || 0).toFixed(1)} us`],
    ["端到端耗时 (独立口径)", mapped.end_to_end_us != null ? `${mapped.end_to_end_us.toFixed(1)} us` : "—"],
    ["模型指纹", fpStatus],
  ]);
  const warns = (mapped.warnings || []).length
    ? "<h4>告警</h4>" + mapped.warnings.map((w) => `<p style="margin:3px 0;color:var(--ambiguous)">${esc(w)}</p>`).join("")
    : "";
  const hotRows = Object.values(mapped.per_node || {}).sort((x, y) => y.duration_us - x.duration_us);
  const hotHtml = hotRows.length
    ? "<h4>热点算子</h4><table>" + hotRows.map((p) => {
        const op = (opByNode && opByNode[p.node_id]) || "";
        return `<tr class="prof-row-click" data-prof-focus="${esc(sideTag)}" data-nid="${esc(p.node_id)}">
          <td><code>${esc(p.node_id)}</code>${op ? `<span class="fold-meta">${esc(op)}</span>` : ""}</td>
          <td style="text-align:right">${p.duration_us.toFixed(1)} us<span class="fold-meta">${(p.share * 100).toFixed(1)}% · ×${p.calls}</span></td>
        </tr>`;
      }).join("") + "</table>"
    : "<p>无已映射热点。</p>";
  const unmHtml = unmappedList.length
    ? `<h4>未映射 / 歧义 / 融合记录 (${unmappedList.length})</h4><table>` + unmappedList.map((u) => {
        const b = classifyUnmapped(u);
        const candStr = (u.candidates || []).length ? `<span class="fold-meta">候选: ${esc(u.candidates.join(", "))}</span>` : "";
        return `<tr>
          <td><span class="prof-badge ${b.cls}">${b.label}</span> #${u.record_index}</td>
          <td><code>${esc(u.node_ref || "—")}</code><span class="fold-meta">${esc(u.reason || "")}</span>${candStr}</td>
        </tr>`;
      }).join("") + "</table>"
    : "";
  return headKv + warns + hotHtml + unmHtml;
}

function showProfileProps(side) {
  if (side) state.profileSide = side;
  const body = $("props-body");
  $("props-title").textContent = "Profile 热点与追溯";
  openProps();
  if (state.mode === "compare") {
    const ma = state.compare.mappedA, mb = state.compare.mappedB;
    if (!ma && !mb) { body.innerHTML = "<p>当前对比尚未导入 Profile。</p>"; return; }
    let deltaHtml = "";
    if (ma && mb && state.compare.match && state.compare.match.matches) {
      const pairs = [];
      for (const m of state.compare.match.matches) {
        const pa = ma.per_node[m.a_node_id], pb = mb.per_node[m.b_node_id];
        if (!pa || !pb) continue;
        const delta = pb.duration_us - pa.duration_us;
        const pct = pa.duration_us > 0 ? (delta / pa.duration_us) * 100 : null;
        pairs.push({ m, pa, pb, delta, pct });
      }
      pairs.sort((x, y) => Math.abs(y.delta) - Math.abs(x.delta));
      deltaHtml = pairs.length
        ? `<h4>A/B 配对耗时变化 (${pairs.length})</h4><table>` + pairs.map((x) => {
            const cls = x.delta > 0 ? "prof-delta-pos" : x.delta < 0 ? "prof-delta-neg" : "";
            const sign = x.delta > 0 ? "+" : "";
            const pctStr = x.pct != null ? ` (${sign}${x.pct.toFixed(1)}%)` : "";
            return `<tr class="prof-row-click" data-delta-a="${esc(x.m.a_node_id)}" data-delta-b="${esc(x.m.b_node_id)}">
              <td><code>${esc(x.m.a_node_id)}</code><span class="fold-meta">${x.pa.duration_us.toFixed(1)} → ${x.pb.duration_us.toFixed(1)} us</span></td>
              <td class="${cls}" style="text-align:right">${sign}${x.delta.toFixed(1)} us${pctStr}</td>
            </tr>`;
          }).join("") + "</table>"
        : "<p>两侧暂无可配对的性能记录。</p>";
    }
    const cur = state.profileSide === "b" ? "b" : "a";
    const tabs = `<div class="prof-tabs">
      <button class="prof-tab ${cur === "a" ? "active" : ""}" data-prof-tab="a">A 侧${ma ? "" : " (未加载)"}</button>
      <button class="prof-tab ${cur === "b" ? "active" : ""}" data-prof-tab="b">B 侧${mb ? "" : " (未加载)"}</button>
    </div>`;
    const secHtml = cur === "a"
      ? renderProfileSection(ma, state.compare.profileSummaryA, state.compare.opByNodeA, "a")
      : renderProfileSection(mb, state.compare.profileSummaryB, state.compare.opByNodeB, "b");
    body.innerHTML = deltaHtml + tabs + secHtml;
    body.querySelectorAll("[data-prof-tab]").forEach((btn) =>
      btn.addEventListener("click", () => showProfileProps(btn.dataset.profTab)));
    body.querySelectorAll("[data-delta-a]").forEach((tr) =>
      tr.addEventListener("click", () => {
        netronFocusId("netron-frame-a", tr.dataset.deltaA, true);
        netronFocusId("netron-frame-b", tr.dataset.deltaB, true);
      }));
  } else {
    if (!state.browse.mapped) { body.innerHTML = "<p>请先导入 Profile 文件。</p>"; return; }
    body.innerHTML = renderProfileSection(
      state.browse.mapped, state.browse.profileSummary, state.browse.opByNode, "browse");
  }
  body.querySelectorAll("[data-prof-focus]").forEach((tr) =>
    tr.addEventListener("click", () => {
      const s = tr.dataset.profFocus, nid = tr.dataset.nid;
      if (s === "browse") netronFocusByName(nid);
      else if (s === "a") netronFocusId("netron-frame-a", nid, true);
      else if (s === "b") netronFocusId("netron-frame-b", nid, true);
    }));
}

// ---------- floating layer panel ----------
function refreshLayerPanel() {
  const panel = $("layer-panel");
  if (hasContent() && !state.layerPanelClosed) {
    const mode = state.mode;
    const rows = [];
    if (mode === "browse" && state.browse.modelId) {
      rows.push(["layer-heat", "性能热力图", getLayer("layer-heat")]);
    }
    if (mode === "compare") {
      rows.push(["layer-diff-mode", "Diff 模式", getLayer("layer-diff-mode")]);
      if (state.compare.diffMode) {
        rows.push(["layer-diff", "Diff 染色", getLayer("layer-diff")]);
        rows.push(["slider-consistent", "一致部分透明度", state.compare.consistentOpacity]);
        rows.push(["sync-view", "点击跟随对侧", getLayer("sync-view")]);
      }
      if (state.compare.mappedA || state.compare.mappedB) {
        rows.push(["layer-cmp-heat", "性能热力图", getLayer("layer-cmp-heat")]);
      }
    }
    const heatOn = (mode === "browse" && getLayer("layer-heat"))
      || (mode === "compare" && (state.compare.mappedA || state.compare.mappedB) && getLayer("layer-cmp-heat"));
    const heatMode = getLayer("heat-mode");
    const hasProf = (mode === "browse" && !!state.browse.mapped)
      || (mode === "compare" && !!(state.compare.mappedA || state.compare.mappedB));
    $("lp-toggles").innerHTML = rows.map(([id, label, checked]) => {
      if (id === "slider-consistent") {
        return `<label class="lp-toggle">一致部分透明度
          <input type="range" id="${id}" min="5" max="100" step="5"
                 value="${Math.round((checked || 0.25) * 100)}" style="width:110px;margin-left:auto">
          <span id="slider-consistent-val">${Math.round((checked || 0.25) * 100)}%</span></label>`;
      }
      return `<label class="lp-toggle"><input type="checkbox" id="${id}" ${checked ? "checked" : ""}> ${esc(label)}</label>`;
    }).join("") +
      (heatOn ? `<label class="lp-toggle" style="color:var(--muted)">着色依据
        <select id="heat-mode" class="menu-select" style="margin-left:auto">
          <option value="duration" ${heatMode === "duration" ? "selected" : ""}>耗时</option>
          <option value="share" ${heatMode === "share" ? "selected" : ""}>占比</option>
        </select></label>` : "") +
      (hasProf ? `<button id="lp-open-profile" class="lp-link-btn">⏱ Profile 热点与追溯</button>` : "");
    for (const [id] of rows) {
      const el = $(id);
      if (!el) continue;
      el.addEventListener("change", () => {
        if (id === "layer-diff-mode") {
          setLayer("layer-diff-mode", el.checked);
          $("diff-nav").classList.toggle("hidden", !(state.mode === "compare" && el.checked));
          refreshLayers();
          refreshLayerPanel();
          if (el.checked) { renderDiffSummary(); }
          else { $("props").classList.add("hidden"); }
          return;
        }
        if (id === "slider-consistent") return;
        setLayer(id, el.checked);
        if (id === "layer-heat" || id === "layer-cmp-heat") { refreshLayerPanel(); refreshLayers(); }
        else if (id === "layer-diff") { refreshLayers(); }
      });
      el.addEventListener("input", () => {
        if (id === "slider-consistent") {
          const v = parseInt(el.value, 10) / 100;
          const val = $("slider-consistent-val");
          if (val) val.textContent = el.value + "%";
          netronSetConsistentOpacity(v);
        }
      });
    }
    const hm = $("heat-mode");
    if (hm) hm.addEventListener("change", () => {
      setLayer("heat-mode", hm.value);
      refreshLayers();
    });
    const lpProf = $("lp-open-profile");
    if (lpProf) lpProf.addEventListener("click", () => showProfileProps());
    panel.classList.remove("hidden");
  } else {
    panel.classList.add("hidden");
  }
}
$("lp-close").addEventListener("click", () => {
  state.layerPanelClosed = true;
  $("layer-panel").classList.add("hidden");
});

// ---------- file inputs ----------
$("file-open").addEventListener("change", (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (f) openModelFile(f);
});
$("file-profile").addEventListener("change", (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (f) openProfileFile(f, "browse");
});
$("file-profile-a").addEventListener("change", (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (f) openProfileFile(f, "a");
});
$("file-profile-b").addEventListener("change", (e) => {
  const f = e.target.files[0]; e.target.value = "";
  if (f) openProfileFile(f, "b");
});
$("w-open").addEventListener("click", () => $("file-open").click());
$("w-pytorch").addEventListener("click", () => setMode("pytorch"));

// ---------- context menu ----------
function closeCtxMenu() { $("ctx-menu").classList.add("hidden"); }
function openCtxMenu(x, y, items) {
  const menu = $("ctx-menu");
  menu.innerHTML = items.map((it) => {
    if (it === "-") return `<div class="ctx-sep"></div>`;
    return `<div class="ctx-item ${it.disabled ? "disabled" : ""}" data-action="${esc(it.action)}">
      <span class="pi-icon">${esc(it.icon || "")}</span>${esc(it.label)}
      ${it.hint ? `<span class="ci-hint">${esc(it.hint)}</span>` : ""}</div>`;
  }).join("");
  menu.classList.remove("hidden");
  menu.style.left = "0px"; menu.style.top = "0px";
  const r = menu.getBoundingClientRect();
  menu.style.left = Math.min(x, window.innerWidth - r.width - 8) + "px";
  menu.style.top = Math.min(y, window.innerHeight - r.height - 8) + "px";
  menu.querySelectorAll("[data-action]").forEach((el) => {
    el.addEventListener("click", () => {
      const act = el.dataset.action;
      closeCtxMenu();
      runAction(act);
    });
  });
}
document.addEventListener("click", (e) => {
  if (!e.target.closest("#ctx-menu")) closeCtxMenu();
});
document.addEventListener("contextmenu", (e) => {
  if (e.target.closest("#props") || e.target.closest("#pt-sidebar") ||
      e.target.closest(".detail-card") || e.target.closest(".modal") ||
      e.target.closest("#palette")) return;
  e.preventDefault();
  if (state.mode === "pytorch") { openCtxMenu(e.clientX, e.clientY, pytorchMenuItems()); return; }
  openCtxMenu(e.clientX, e.clientY, canvasMenuItems());
});

function canvasMenuItems() {
  const items = [
    { action: "open", icon: "📄", label: "打开模型…", hint: "O" },
    { action: "compare", icon: "⇆", label: "对比两个模型…", hint: "D" },
    { action: "pytorch", icon: "🐍", label: "PyTorch 项目…" },
    "-",
    { action: "props-model", icon: "ⓘ", label: "模型属性", disabled: !state.browse.meta },
  ];
  if (state.mode === "compare") {
    items.push({ action: "load-profile-a", icon: "⏱", label: "加载 Profile A…", disabled: !state.compare.aModelId });
    items.push({ action: "load-profile-b", icon: "⏱", label: "加载 Profile B…", disabled: !state.compare.bModelId });
    if (state.compare.mappedA || state.compare.mappedB) {
      items.push({ action: "props-profile", icon: "📊", label: "Profile 热点与追溯" });
    }
  } else {
    items.push({ action: "load-profile", icon: "⏱", label: "加载 Profile…", disabled: !state.browse.modelId });
    if (state.browse.mapped) {
      items.push({ action: "props-profile", icon: "📊", label: "Profile 热点与追溯" });
    }
  }
  items.push("-",
    { action: "panel-layers", icon: "▤", label: "图层面板" },
    { action: "palette", icon: "⌘", label: "命令面板", hint: "⌘K" },
  );
  if (state.mode === "compare" && state.compare.diffId) {
    items.push("-");
    for (const f of ["json", "csv", "md", "html"]) {
      items.push({ action: `export:${f}`, icon: "↧", label: `导出 Diff ${f.toUpperCase()}` });
    }
    if (state.compare.profileIdA) {
      items.push({ action: "export:pa:json", icon: "↧", label: "导出 Profile A JSON" });
      items.push({ action: "export:pa:csv", icon: "↧", label: "导出 Profile A CSV" });
    }
    if (state.compare.profileIdB) {
      items.push({ action: "export:pb:json", icon: "↧", label: "导出 Profile B JSON" });
      items.push({ action: "export:pb:csv", icon: "↧", label: "导出 Profile B CSV" });
    }
  }
  if (state.mode === "browse" && state.browse.profileId) {
    items.push("-");
    items.push({ action: "export:pjson", icon: "↧", label: "导出 Profile JSON" });
    items.push({ action: "export:pcsv", icon: "↧", label: "导出 Profile CSV" });
    items.push({ action: "export:pmd", icon: "↧", label: "导出 Profile MD" });
  }
  return items;
}

function pytorchMenuItems() {
  return [
    { action: "pt-toggle", icon: "▦", label: "概览 / FX 详细切换" },
    { action: "pt-back", icon: "←", label: "返回模型画布" },
  ];
}

function runAction(action) {
  switch (action) {
    case "open": $("file-open").click(); break;
    case "compare": openCompareDialog(); break;
    case "pytorch": setMode("pytorch"); break;
    case "props-model": showModelProps(); break;
    case "props-profile": showProfileProps(); break;
    case "load-profile": $("file-profile").click(); break;
    case "load-profile-a": $("file-profile-a").click(); break;
    case "load-profile-b": $("file-profile-b").click(); break;
    case "panel-layers":
      state.layerPanelClosed = false;
      refreshLayerPanel();
      break;
    case "palette": openPalette(); break;
    case "pt-toggle": {
      if (!state.pytorch.result) { toast("请先加载 PyTorch 项目"); break; }
      state.pytorch.view = state.pytorch.view === "overview" ? "detail" : "overview";
      renderPtMain();
      break;
    }
    case "pt-back": setMode("browse"); break;
    default:
      if (action.startsWith("export:")) exportAs(action.slice(7));
  }
}

async function exportAs(fmt) {
  try {
    if (fmt.startsWith("pa:") || fmt.startsWith("pb:")) {
      const side = fmt[1];
      const realFmt = fmt.slice(3);
      const pid = side === "a" ? state.compare.profileIdA : state.compare.profileIdB;
      if (!pid) { toast(`当前没有 ${side.toUpperCase()} 侧 profile`); return; }
      await apiDownload("/api/export/profile", { profile_id: pid, format: realFmt },
        `profile_${side}_report.${realFmt}`);
    } else if (fmt.startsWith("p")) {
      if (!state.browse.profileId) { toast("当前没有已映射的 profile"); return; }
      await apiDownload("/api/export/profile", { profile_id: state.browse.profileId, format: fmt.slice(1) },
        `profile_report.${fmt.slice(1)}`);
    } else {
      if (!state.compare.diffId) { toast("当前没有对比结果"); return; }
      await apiDownload("/api/export/diff", { diff_id: state.compare.diffId, format: fmt }, `diff_report.${fmt}`);
    }
    toast("已导出");
  } catch (err) { toast(`导出失败: ${err.message}`); }
}

// ---------- command palette ----------
let paletteSel = 0;
let paletteEntries = [];

function paletteActions() {
  const acts = [
    { icon: "📄", label: "打开模型…", hint: "O", run: () => $("file-open").click() },
    { icon: "⇆", label: "对比两个模型…", hint: "D", run: openCompareDialog },
    { icon: "🐍", label: "PyTorch 项目…", run: () => setMode("pytorch") },
    { icon: "⌘", label: "命令面板帮助（↑↓ 选择，↵ 执行）", run: () => {} },
  ];
  if (state.browse.meta) acts.push({ icon: "ⓘ", label: "模型属性", run: showModelProps });
  if (state.mode === "compare") {
    if (state.compare.aModelId) acts.push({ icon: "⏱", label: "加载 Profile A…", run: () => $("file-profile-a").click() });
    if (state.compare.bModelId) acts.push({ icon: "⏱", label: "加载 Profile B…", run: () => $("file-profile-b").click() });
    if (state.compare.mappedA || state.compare.mappedB) {
      acts.push({ icon: "📊", label: "Profile 热点与追溯", run: () => showProfileProps() });
    }
  } else if (state.browse.modelId) {
    acts.push({ icon: "⏱", label: "加载 Profile…", run: () => $("file-profile").click() });
    if (state.browse.mapped) acts.push({ icon: "📊", label: "Profile 热点与追溯", run: () => showProfileProps() });
  }
  if (state.mode === "compare" && state.compare.diffId) {
    for (const f of ["json", "csv", "md", "html"]) {
      acts.push({ icon: "↧", label: `导出 Diff ${f.toUpperCase()}`, run: () => exportAs(f) });
    }
    if (state.compare.profileIdA) {
      acts.push({ icon: "↧", label: "导出 Profile A JSON", run: () => exportAs("pa:json") });
      acts.push({ icon: "↧", label: "导出 Profile A CSV", run: () => exportAs("pa:csv") });
    }
    if (state.compare.profileIdB) {
      acts.push({ icon: "↧", label: "导出 Profile B JSON", run: () => exportAs("pb:json") });
      acts.push({ icon: "↧", label: "导出 Profile B CSV", run: () => exportAs("pb:csv") });
    }
    acts.push({ icon: "▤", label: "差异摘要", run: () => {
      if (!state.compare.diffMode) { toast("请先开启 Diff 模式"); return; }
      renderDiffSummary();
      openProps();
    }});
  }
  if (state.browse.profileId) {
    acts.push({ icon: "↧", label: "导出 Profile JSON", run: () => exportAs("pjson") });
    acts.push({ icon: "↧", label: "导出 Profile MD", run: () => exportAs("pmd") });
  }
  return acts;
}

function paletteNodeMatches(q) {
  const out = [];
  if (state.mode === "browse" && state.browse.ir) {
    for (const n of state.browse.ir.nodes) {
      const hay = `${n.id} ${n.display_name} ${n.op_type} ${(n.inputs || []).join(" ")} ${(n.outputs || []).join(" ")}`.toLowerCase();
      if (hay.includes(q)) out.push({ icon: "▪", label: `${n.display_name}`, sub: `${n.op_type}`, run: () => {
        setMode("browse");
        netronFocusByName(n.display_name || n.id);
      }});
    }
  } else if (state.mode === "compare") {
    for (const [id, n] of Object.entries(state.compare.nodesA)) {
      if (`${id} ${n.display} ${n.op}`.toLowerCase().includes(q))
        out.push({ icon: "🅐", label: `${n.display || id}`, sub: `${n.op} · A 侧`, run: () => {
          netronFocusId("netron-frame-a", id);
        }});
    }
    for (const [id, n] of Object.entries(state.compare.nodesB)) {
      if (`${id} ${n.display} ${n.op}`.toLowerCase().includes(q))
        out.push({ icon: "🅑", label: `${n.display || id}`, sub: `${n.op} · B 侧`, run: () => {
          netronFocusId("netron-frame-b", id);
        }});
    }
  } else if (state.mode === "pytorch" && state.pytorch.result && state.pytorch.result.ok) {
    for (const n of flattenClient(state.pytorch.result.module_tree, 0)) {
      if (`${n.path} ${n.class_name}`.toLowerCase().includes(q))
        out.push({ icon: "▪", label: `${n.class_name}`, sub: n.path || "(root)", run: () => {
          showPtDetail(n.path);
        }});
    }
  }
  return out.slice(0, 40);
}

function openPalette() {
  $("palette").classList.remove("hidden");
  $("palette-input").value = "";
  $("palette-input").focus();
  renderPalette();
}
function closePalette() { $("palette").classList.add("hidden"); }

function renderPalette() {
  const q = $("palette-input").value.trim().toLowerCase();
  const acts = paletteActions().filter((a) => !q || a.label.toLowerCase().includes(q));
  const nodes = q ? paletteNodeMatches(q) : [];
  paletteEntries = [
    ...acts.map((a) => ({ ...a, kind: "act" })),
    ...nodes.map((n) => ({ ...n, kind: "node" })),
  ];
  paletteSel = Math.min(paletteSel, Math.max(0, paletteEntries.length - 1));
  $("palette-list").innerHTML = paletteEntries.map((e, i) => `
    <div class="palette-item ${i === paletteSel ? "sel" : ""}" data-i="${i}">
      <span class="pi-icon">${e.icon}</span>
      <span>${esc(e.label)} ${e.sub ? `<span class="pi-sub">— ${esc(e.sub)}</span>` : ""}</span>
      ${e.hint ? `<span class="pi-hint">${esc(e.hint)}</span>` : ""}
    </div>`).join("") || `<div class="palette-item"><span class="pi-sub">无匹配</span></div>`;
  $("palette-list").querySelectorAll(".palette-item[data-i]").forEach((el) => {
    el.addEventListener("click", () => {
      const entry = paletteEntries[parseInt(el.dataset.i, 10)];
      closePalette();
      entry.run();
    });
  });
  const sel = $("palette-list").querySelector(".palette-item.sel");
  if (sel) sel.scrollIntoView({ block: "nearest" });
}

$("palette-input").addEventListener("input", () => { paletteSel = 0; renderPalette(); });
$("palette-input").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); paletteSel = Math.min(paletteSel + 1, paletteEntries.length - 1); renderPalette(); }
  else if (e.key === "ArrowUp") { e.preventDefault(); paletteSel = Math.max(paletteSel - 1, 0); renderPalette(); }
  else if (e.key === "Enter") {
    e.preventDefault();
    const entry = paletteEntries[paletteSel];
    if (entry) { closePalette(); entry.run(); }
  }
});
$("palette").addEventListener("click", (e) => {
  if (e.target === $("palette")) closePalette();
});

// ---------- pytorch ----------
$("pt-load").addEventListener("click", loadPytorch);
$("pt-view-toggle").addEventListener("click", () => runAction("pt-toggle"));
$("pt-back").addEventListener("click", () => runAction("pt-back"));

function parseLeafRules(text) {
  return text.split("\n").map((l) => l.trim()).filter(Boolean).map((l) => {
    if (l.startsWith("class:")) return { class_name: l.slice(6).trim() };
    if (l.startsWith("path:")) return { path_pattern: l.slice(5).trim() };
    return { class_name: l };
  });
}

async function loadPytorch() {
  setStatus($("pt-status"), "子进程加载中…");
  try {
    const res = await apiPost("/api/pytorch/load", {
      project_path: $("pt-project").value.trim(),
      import_path: $("pt-import").value.trim(),
      class_name: $("pt-class").value.trim(),
      leaf_rules: parseLeafRules($("pt-leaves").value),
      trace: true,
    });
    state.pytorch.result = res;
    if (!res.ok) {
      setStatus($("pt-status"), `加载失败: ${res.error}`, "err");
      return;
    }
    const fxCount = res.fx_graph && Array.isArray(res.fx_graph.nodes) ? res.fx_graph.nodes.length : 0;
    const msg = res.degraded
      ? `已加载模块树 (${countModules(res.module_tree)} 模块) · ⚠ FX 追踪失败，仅模块树: ${res.fx_error}`
      : `已加载模块树 (${countModules(res.module_tree)} 模块) · FX 算子图已捕获 (${fxCount} 节点)`;
    setStatus($("pt-status"), msg, res.degraded ? "err" : "ok");
    refreshWelcome();
    refreshLayerPanel();
    renderPtMain();
  } catch (e) {
    setStatus($("pt-status"), `加载失败: ${e.message}`, "err");
  }
}
function countModules(tree) {
  let n = 1;
  for (const c of tree.children || []) n += countModules(c);
  return n;
}
function totalModuleParams(tree) {
  let n = tree.param_count || 0;
  for (const c of tree.children || []) n += totalModuleParams(c);
  return n;
}
function flattenClient(tree, depth) {
  const out = [{ path: tree.path, class_name: tree.class_name, depth,
                 param_count: tree.param_count, param_bytes: tree.param_bytes,
                 is_leaf: tree.is_leaf }];
  for (const c of tree.children || []) out.push(...flattenClient(c, depth + 1));
  return out;
}

function renderPtTreeHtml(tree, overview) {
  const html = [];
  const walk = (node, depth) => {
    const collapsed = overview && (node.is_leaf || !(node.children || []).length);
    html.push(`<div class="pt-row" data-path="${esc(node.path)}" style="padding-left:${depth * 18}px">
      <span><b>${esc(node.class_name)}</b> <span style="color:var(--muted)">${esc(node.path || "(root)")}</span>
      ${node.is_leaf ? '<span class="pt-leaf">leaf</span>' : ""}
      ${node.param_count ? `<span style="color:var(--muted)">${node.param_count.toLocaleString()} params</span>` : ""}</span>
    </div>`);
    if (collapsed) return;
    for (const c of node.children || []) walk(c, depth + 1);
  };
  walk(tree, 0);
  return html.join("");
}

function bindPtTreeClicks() {
  $("pt-main").querySelectorAll(".pt-row").forEach((el) =>
    el.addEventListener("click", () => {
      $("pt-main").querySelectorAll(".pt-row").forEach((r) => r.classList.remove("sel"));
      el.classList.add("sel");
      state.pytorch.selected = el.dataset.path;
      showPtDetail(el.dataset.path);
    }));
}

function renderPtMain() {
  const res = state.pytorch.result;
  if (!res || !res.ok) { $("pt-main").innerHTML = ""; return; }
  const overview = state.pytorch.view === "overview";
  const toggleBtn = $("pt-view-toggle");
  if (toggleBtn) toggleBtn.textContent = overview ? "切到 FX 详细" : "切到模块概览";
  const fxNodes = res.fx_graph && Array.isArray(res.fx_graph.nodes) ? res.fx_graph.nodes : [];
  const modCount = countModules(res.module_tree);
  const paramSum = res.module_tree.total_param_count ?? totalModuleParams(res.module_tree);
  const fxBadge = fxNodes.length
    ? `<span class="pt-badge ok">FX 已捕获: ${fxNodes.length} 节点</span>`
    : `<span class="pt-badge warn">⚠ FX 降级</span>`;
  const headHtml = `<div class="pt-head">
    <b>${overview ? "模块概览" : "FX 算子图详细"}</b>
    <span>${modCount} 模块 · ${paramSum.toLocaleString()} params</span>
    ${fxBadge}
  </div>`;
  if (overview) {
    $("pt-main").innerHTML = headHtml + renderPtTreeHtml(res.module_tree, true);
    bindPtTreeClicks();
    return;
  }
  if (fxNodes.length) {
    const rowsHtml = fxNodes.map((n, i) => `
      <tr class="pt-fx-row" data-fx-idx="${i}">
        <td style="color:var(--muted)">${i}</td>
        <td><span class="pt-fx-op">${esc(n.op)}</span></td>
        <td><code>${esc(n.name)}</code></td>
        <td><code>${esc(n.target)}</code></td>
        <td><code>${esc(JSON.stringify(n.args || []))}</code></td>
      </tr>`).join("");
    $("pt-main").innerHTML = headHtml +
      `<table class="pt-fx-table"><thead><tr><th>#</th><th>op</th><th>name</th><th>target</th><th>args</th></tr></thead><tbody>${rowsHtml}</tbody></table>`;
    $("pt-main").querySelectorAll(".pt-fx-row").forEach((tr) => {
      tr.addEventListener("click", () => {
        $("pt-main").querySelectorAll(".pt-fx-row").forEach((r) => r.classList.remove("sel"));
        tr.classList.add("sel");
        showFxDetail(fxNodes[parseInt(tr.dataset.fxIdx, 10)]);
      });
    });
  } else {
    const warnBanner = `<div class="pt-warn-banner">
      <b>FX 追踪失败，已降级为模块树视图</b>
      <code>${esc(res.fx_error || "未生成 FX 图")}</code>
    </div>`;
    $("pt-main").innerHTML = headHtml + warnBanner + renderPtTreeHtml(res.module_tree, false);
    bindPtTreeClicks();
  }
}

function showFxDetail(node) {
  const res = state.pytorch.result;
  if (!node || !res || !res.ok) return;
  openProps();
  $("props-title").textContent = "FX 节点属性";
  let modHtml = "";
  if (node.op === "call_module") {
    const flat = flattenClient(res.module_tree, 0);
    const mod = flat.find((x) => x.path === node.target);
    if (mod) {
      modHtml = "<h4>对应模块参数</h4>" + kvTable([
        ["类名", mod.class_name],
        ["路径", mod.path || "(root)"],
        ["参数量", mod.param_count],
        ["参数字节", mod.param_bytes || 0],
        ["leaf", mod.is_leaf ? "是" : "否"],
      ]);
    }
  }
  $("props-body").innerHTML = kvTable([
    ["名称", node.name],
    ["op", node.op],
    ["target", node.target],
    ["args", node.args || []],
    ["kwargs", node.kwargs || {}],
  ]) + modHtml;
}

function showPtDetail(path) {
  const res = state.pytorch.result;
  if (path == null || !res || !res.ok) { $("props").classList.add("hidden"); return; }
  const flat = flattenClient(res.module_tree, 0);
  const n = flat.find((x) => x.path === path);
  if (!n) return;
  openProps();
  $("props-title").textContent = "模块属性";
  $("props-body").innerHTML = kvTable([
    ["类名", n.class_name], ["路径", n.path || "(root)"],
    ["参数量", n.param_count], ["参数字节", n.param_bytes || 0],
    ["leaf", n.is_leaf ? "是" : "否"],
  ]) + (res.fx_error ? `<p style="color:var(--ambiguous)">FX 诊断: <code>${esc(res.fx_error)}</code></p>` : "");
}

// ---------- keyboard ----------
window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
    e.preventDefault();
    openPalette();
    return;
  }
  if (e.key === "Escape") {
    closeCtxMenu();
    $("dlg-compare").classList.add("hidden");
    closePalette();
    return;
  }
  const inField = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
  if (inField || e.metaKey || e.ctrlKey) return;
  if (e.key === "o" || e.key === "O") { e.preventDefault(); $("file-open").click(); }
  else if (e.key === "d" || e.key === "D") { e.preventDefault(); openCompareDialog(); }
});

// ---------- debug/test hook ----------
window.__mtbx = { state, applyBrowseNetronView, applyCompareNetronViews,
  netronApplyDiffTint, netronFocusId, refreshLayers, refreshLayerPanel,
  showProfileProps, computeCompareHeatMaps };

// ---------- init ----------
(async function init() {
  setMode("browse");
  try {
    const h = await apiGet("/api/health");
    $("sb-right").textContent = h.torch_available ? "" : "torch 不可用（PyTorch 功能受限）";
  } catch (e) {
    $("sb-right").textContent = "无法连接后端服务";
  }
})();
