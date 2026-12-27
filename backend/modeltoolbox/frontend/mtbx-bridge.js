// Bridge between ModelToolbox and the vendored official Netron viewer.
// All functions talk to a same-origin Netron iframe through its internal
// `window.__view__` API. Init with initBridge({ $, state, getLayer,
// DIFF_TINT, toast, setStatusText, findPartner }).

let deps = {
    $: (id) => document.getElementById(id),
    state: null,
    getLayer: () => false,
    DIFF_TINT: {},
    toast: () => {},
    setStatusText: () => {},
    findPartner: () => null,
    openPalette: () => {},
    closeModals: () => {},
    openContextMenu: () => {},
    closeContextMenu: () => {},
    getCompareHeatMaps: () => ({ a: {}, b: {} }),
};

const DIFF_BORDER = {
    added: "#2da44e", removed: "#f85149", op_changed: "#ff7b72",
    attr_changed: "#f0883e", shape_changed: "#db61a2", dtype_changed: "#a371f7",
    param_changed: "#58a6ff", connection_changed: "#d29922", ambiguous: "#e3b341",
};

export function initBridge(d) {
    deps = Object.assign(deps, d);
}

const READY_POLL_MS = 400;
const READY_TRIES = 240; // dual viewers parse slowly; give them a long window

function frameReady(frameId, cb) {
    const f = deps.$(frameId);
    const ready = () => {
        if (!f || !f.src) return false;
        let expectedSearch = "";
        try {
            expectedSearch = new URL(f.src, window.location.href).search;
        } catch (e) { return false; }
        let w = null;
        try {
            w = f.contentWindow;
            if (w && w.location && w.location.search === expectedSearch &&
                w.__view__ && w.__view__._target &&
                w.__view__._target._table && w.__view__._target._table.size > 0) {
                cb(w);
                return true;
            }
        } catch (e) { /* frame still loading */ }
        return false;
    };
    if (ready()) return;
    let tries = 0;
    const t = setInterval(() => {
        tries += 1;
        if (ready() || tries > READY_TRIES) clearInterval(t);
    }, READY_POLL_MS);
}

function frameOrWindowError(frameId) {
    try {
        return deps.$(frameId).contentWindow.__mtbxBridgeErr || null;
    } catch (e) { return null; }
}

function nodesMetaForSide(side) {
    if (side === "a") return (deps.state && deps.state.compare && deps.state.compare.nodesA) || {};
    if (side === "b") return (deps.state && deps.state.compare && deps.state.compare.nodesB) || {};
    const ir = deps.state && deps.state.browse && deps.state.browse.ir;
    if (!ir || !Array.isArray(ir.nodes)) return {};
    const out = {};
    for (const n of ir.nodes) {
        out[n.id] = {
            op: n.op_type,
            display: n.display_name,
            outputs: (n.outputs || []).filter(Boolean),
        };
    }
    return out;
}

function extractModelOutputs(modelNode) {
    const out = [];
    if (!modelNode) return out;
    const collect = (args) => {
        if (!Array.isArray(args)) return;
        for (const arg of args) {
            const vals = arg && arg.value;
            if (!Array.isArray(vals)) continue;
            for (const val of vals) {
                if (val && typeof val.name === "string" && val.name) {
                    out.push(val.name);
                }
            }
        }
    };
    collect(modelNode.outputs);
    if (out.length === 0 && Array.isArray(modelNode.chain) && modelNode.chain.length > 0) {
        collect(modelNode.chain[modelNode.chain.length - 1].outputs);
    }
    return out;
}

function buildNodeResolver(nodesMeta) {
    const byOutput = new Map();
    const byExactId = new Set();
    const dupBaseNames = new Set();
    if (nodesMeta && typeof nodesMeta === "object") {
        for (const [nid, meta] of Object.entries(nodesMeta)) {
            byExactId.add(nid);
            const m = /^(.+)#\d+$/.exec(nid);
            if (m) dupBaseNames.add(m[1]);
            const outs = meta && meta.outputs;
            if (Array.isArray(outs)) {
                for (const t of outs) {
                    if (!t) continue;
                    if (!byOutput.has(t)) byOutput.set(t, nid);
                    else if (byOutput.get(t) !== nid) byOutput.set(t, null);
                }
            }
        }
    }
    return function resolve(modelNode, gnode) {
        if (!gnode || gnode.class !== "graph-node") return null;
        for (const t of extractModelOutputs(modelNode)) {
            const hit = byOutput.get(t);
            if (hit) return hit;
        }
        const name = modelNode && modelNode.name;
        if (name) {
            if (byExactId.size === 0) return name;
            if (byExactId.has(name) && !dupBaseNames.has(name)) return name;
            if (byExactId.has(name)) return name;
        }
        return null;
    };
}

export function netronHideChrome(frameId) {
    frameReady(frameId, (w) => {
        const doc = deps.$(frameId).contentDocument;
        let st = doc.getElementById("mtbx-style");
        if (!st) {
            st = doc.createElement("style");
            st.id = "mtbx-style";
            doc.head.appendChild(st);
        }
        st.textContent =
            ".toolbar, #menu-button, #titlebar { display: none !important; }\n" +
            ":root { --mtbx-consistent-opacity: " + deps.state.compare.consistentOpacity + "; }\n" +
            "g.mtbx-consistent { opacity: var(--mtbx-consistent-opacity) !important; }\n" +
            "g.mtbx-folded { opacity: 0.08 !important; }\n" +
            "path.mtbx-consistent-edge { opacity: var(--mtbx-consistent-opacity) !important; }\n" +
            "path.mtbx-folded-edge { opacity: 0.08 !important; }\n" +
            "text.mtbx-consistent-label { opacity: var(--mtbx-consistent-opacity) !important; }\n" +
            "text.mtbx-folded-label { opacity: 0.08 !important; }\n" +
            "path.mtbx-diff-border { stroke-width: 3px !important; }\n" +
            "path.mtbx-group-hl { stroke: #0969da !important; stroke-width: 3px !important; }\n" +
            "g.node { transition: opacity .25s; }\n" +
            "path, text.edge-label { transition: opacity .25s; }";
    });
}

export function netronSetConsistentOpacity(v) {
    deps.state.compare.consistentOpacity = v;
    for (const frameId of ["netron-frame-a", "netron-frame-b", "netron-frame"]) {
        let f = null;
        try { f = deps.$(frameId); } catch (e) { continue; }
        if (!f) continue;
        try {
            const de = f.contentDocument && f.contentDocument.documentElement;
            if (de) de.style.setProperty("--mtbx-consistent-opacity", String(v));
        } catch (e) { /* frame not ready */ }
    }
}

// ---- browse-mode heatmap ------------------------------------------------

let heatSeq = 0;

export function netronApplyHeat(heatMap, attempt) {
    const seq = attempt ? heatSeq : ++heatSeq;
    frameReady("netron-frame", (w) => {
        if (seq !== heatSeq) return;
        const doc = deps.$("netron-frame").contentDocument;
        doc.querySelectorAll("path.mtbx-heat").forEach((p) => {
            p.classList.remove("mtbx-heat");
            p.style.fill = "";
        });
        let hit = 0;
        let built = 0;
        const target = w.__view__._target;
        const resolve = buildNodeResolver(nodesMetaForSide("browse"));
        // Resolve each Netron graph-node object back to its canonical GraphIR
        // node.id (prefers output tensor match so unnamed/duplicate nodes work).
        for (const [modelNode, gnode] of target._table.entries()) {
            if (!gnode || gnode.class !== "graph-node" || !gnode.element) continue;
            const paths = gnode.element.querySelectorAll("g.node-item path");
            if (paths.length) built += 1;
            const nid = resolve(modelNode, gnode);
            if (!nid) continue;
            const color = heatMap[nid];
            if (color && paths.length) {
                for (const p of paths) { p.style.fill = color; p.classList.add("mtbx-heat"); }
                hit += 1;
            }
        }
        // Netron builds node DOM after the model table exists — retry while
        // no node element has been built yet.
        if (built === 0 && (attempt || 0) < 40) {
            setTimeout(() => { if (seq === heatSeq) netronApplyHeat(heatMap, (attempt || 0) + 1); }, 400);
            return;
        }
        if (Object.keys(heatMap).length) {
            deps.setStatusText(
                hit ? `热力图已应用：${hit}/${Object.keys(heatMap).length} 节点着色（Netron 渲染）`
                    : "热力图：Netron 中未匹配到节点",
                hit ? "ok" : "err");
        }
    });
}

// ---- compare-mode diff view ----------------------------------------------

const diffSeq = {};

// view: { consistentNodes:Set, nodeKinds:{id:kind}, edgeKinds:{tensor:{kind}},
//         edgeKindsByPair:{key:{kind}}, heatMap:{id:color}, foldedNodes:Set,
//         highlightedNodes:Set }
export function netronApplyDiffView(frameId, side, view, attempt) {
    const seq = attempt ? diffSeq[frameId] : (diffSeq[frameId] = (diffSeq[frameId] || 0) + 1);
    frameReady(frameId, (w) => {
        if (seq !== diffSeq[frameId]) return;
        const doc = deps.$(frameId).contentDocument;
        doc.querySelectorAll("path.mtbx-heat").forEach((p) => {
            p.classList.remove("mtbx-heat");
            p.style.fill = "";
        });
        doc.querySelectorAll("g.mtbx-consistent").forEach((g) => g.classList.remove("mtbx-consistent"));
        doc.querySelectorAll("g.mtbx-folded").forEach((g) => g.classList.remove("mtbx-folded"));
        doc.querySelectorAll("path.mtbx-consistent-edge, path.mtbx-folded-edge, path.mtbx-diff-edge").forEach((p) => {
            p.classList.remove("mtbx-consistent-edge", "mtbx-folded-edge", "mtbx-diff-edge");
            p.style.stroke = "";
        });
        doc.querySelectorAll("text.mtbx-consistent-label, text.mtbx-folded-label").forEach((t) => {
            t.classList.remove("mtbx-consistent-label", "mtbx-folded-label");
        });
        doc.querySelectorAll("path.mtbx-diff-border").forEach((p) => {
            p.classList.remove("mtbx-diff-border");
            p.style.stroke = "";
            p.style.strokeDasharray = "";
        });
        doc.querySelectorAll("path.mtbx-group-hl").forEach((p) => {
            p.classList.remove("mtbx-group-hl");
        });
        netronHideChrome(frameId);

        const heatMap = view.heatMap || {};
        const foldedNodes = view.foldedNodes || new Set();
        const highlightedNodes = view.highlightedNodes || new Set();
        const consistentNodes = view.consistentNodes || new Set();
        const nodeKinds = view.nodeKinds || {};
        const edgeKinds = view.edgeKinds || {};
        const edgeKindsByPair = view.edgeKindsByPair || {};

        const target = w.__view__._target;
        const resolve = buildNodeResolver(nodesMetaForSide(side));
        let built = 0;
        for (const [modelNode, gnode] of target._table.entries()) {
            if (!gnode || gnode.class !== "graph-node" || !gnode.element) continue;
            const paths = gnode.element.querySelectorAll("g.node-item path");
            const border = gnode.element.querySelector("path.node-border");
            if (paths.length) built += 1;
            const nid = resolve(modelNode, gnode);
            if (!nid) continue;

            if (foldedNodes.has(nid)) {
                gnode.element.classList.add("mtbx-folded");
            } else if (consistentNodes.has(nid)) {
                gnode.element.classList.add("mtbx-consistent");
            }

            const diffKind = nodeKinds[nid];
            const heatCol = heatMap[nid];
            if (heatCol && diffKind) {
                // Dual-channel coexistence: Fill = Heatmap, Border = Diff (stroke + dash pattern)
                for (const p of paths) {
                    p.style.fill = heatCol;
                    p.classList.add("mtbx-heat");
                }
                if (border) {
                    border.classList.add("mtbx-diff-border");
                    border.style.stroke = DIFF_BORDER[diffKind] || deps.DIFF_TINT[diffKind] || "#cf222e";
                    border.style.strokeDasharray =
                        diffKind === "removed" ? "5 3" : diffKind === "ambiguous" ? "2 2.5" : "";
                }
            } else if (heatCol) {
                for (const p of paths) {
                    p.style.fill = heatCol;
                    p.classList.add("mtbx-heat");
                }
            } else if (diffKind && deps.DIFF_TINT[diffKind]) {
                for (const p of paths) {
                    p.style.fill = deps.DIFF_TINT[diffKind];
                    p.classList.add("mtbx-heat");
                }
                if (border && (diffKind === "removed" || diffKind === "ambiguous")) {
                    border.classList.add("mtbx-diff-border");
                    border.style.stroke = DIFF_BORDER[diffKind] || deps.DIFF_TINT[diffKind];
                    border.style.strokeDasharray = diffKind === "removed" ? "5 3" : "2 2.5";
                }
            }

            if (highlightedNodes.has(nid) && border) {
                border.classList.add("mtbx-group-hl");
            }
        }
        // edges: walk Netron's live edge map so fan-out branches sharing a
        // tensor name are all covered and endpoint states stay aligned.
        const lookupEdgeInfo = (srcId, dstId, tensor) => {
            const exactKey = (srcId || "") + "\0" + (dstId || "") + "\0" + (tensor || "");
            if (exactKey in edgeKindsByPair) return edgeKindsByPair[exactKey];
            const pairKey = (srcId || "") + "\0" + (dstId || "");
            if (pairKey in edgeKindsByPair) return edgeKindsByPair[pairKey];
            if (tensor && (tensor in edgeKinds)) return edgeKinds[tensor];
            return null;
        };
        const edgesMap = target.edges || target._edges;
        if (edgesMap && typeof edgesMap.values === "function") {
            for (const entry of edgesMap.values()) {
                const edge = entry && entry.label;
                if (!edge || !edge.element) continue;
                const srcId = edge.from && edge.from.class === "graph-node"
                    ? (resolve(edge.from.value, edge.from) || "") : "";
                const dstId = edge.to && edge.to.class === "graph-node"
                    ? (resolve(edge.to.value, edge.to) || "") : "";
                const tensor = (edge.value && edge.value.value && typeof edge.value.value.name === "string" && edge.value.value.name)
                    || (edge.id || "").replace(/^edge-/, "");
                const info = lookupEdgeInfo(srcId, dstId, tensor);
                if (srcId && dstId && foldedNodes.has(srcId) && foldedNodes.has(dstId)) {
                    edge.element.classList.add("mtbx-folded-edge");
                    if (edge.labelElement) edge.labelElement.classList.add("mtbx-folded-label");
                } else if (
                    info && info.kind === "unchanged" && (srcId || dstId) &&
                    (!srcId || consistentNodes.has(srcId) || foldedNodes.has(srcId)) &&
                    (!dstId || consistentNodes.has(dstId) || foldedNodes.has(dstId))
                ) {
                    edge.element.classList.add("mtbx-consistent-edge");
                    if (edge.labelElement) edge.labelElement.classList.add("mtbx-consistent-label");
                } else if (info && info.kind !== "unchanged" && deps.DIFF_TINT[info.kind]) {
                    edge.element.style.stroke = deps.DIFF_TINT[info.kind];
                    edge.element.classList.add("mtbx-diff-edge");
                }
            }
        } else {
            doc.querySelectorAll("path.edge-path").forEach((el) => {
                const tensor = (el.id || "").replace(/^edge-/, "");
                const info = tensor ? edgeKinds[tensor] : null;
                if (!info) return;
                if (info.kind === "unchanged") {
                    el.classList.add("mtbx-consistent-edge");
                } else if (deps.DIFF_TINT[info.kind]) {
                    el.style.stroke = deps.DIFF_TINT[info.kind];
                    el.classList.add("mtbx-diff-edge");
                }
            });
        }
        // Netron builds node DOM after the model table exists — retry until
        // rendered, otherwise the view silently lands nowhere.
        if (built === 0 && (attempt || 0) < 40) {
            setTimeout(() => { if (seq === diffSeq[frameId]) netronApplyDiffView(frameId, side, view, (attempt || 0) + 1); }, 400);
            return;
        }
    });
}

export function netronFocusId(frameId, nodeName, silent) {
    frameReady(frameId, (w) => {
        const t = w.__view__._target;
        const side = frameId === "netron-frame-a" ? "a" : frameId === "netron-frame-b" ? "b" : "browse";
        const resolve = buildNodeResolver(nodesMetaForSide(side));
        let fallback = null;
        for (const [modelNode, gnode] of t._table.entries()) {
            if (!gnode || gnode.class !== "graph-node") continue;
            if (resolve(modelNode, gnode) === nodeName) {
                t.scrollTo(t.select([modelNode], null));
                return;
            }
            if (!fallback && modelNode && modelNode.name === nodeName) {
                fallback = modelNode;
            }
        }
        if (fallback) {
            t.scrollTo(t.select([fallback], null));
            return;
        }
        if (!silent) deps.toast("该节点在另一侧无对应（或为歧义）");
    });
}

let followLock = false;

export function netronWireFollow(frameId, side) {
    frameReady(frameId, (w) => {
        const doc = deps.$(frameId).contentDocument;
        if (!doc || doc.__mtbxFollowWired) return;
        doc.__mtbxFollowWired = true;
        doc.addEventListener("click", (ev) => {
            if (!deps.getLayer("sync-view")) return;
            if (deps.state.mode !== "compare" || !deps.state.compare.useNetronCompare) return;
            if (followLock) return;
            const g = ev.target && ev.target.closest && ev.target.closest("g.node");
            if (!g) return;
            let name = null;
            const table = w.__view__ && w.__view__._target && w.__view__._target._table;
            if (table) {
                const resolve = buildNodeResolver(nodesMetaForSide(side));
                for (const [modelNode, gnode] of table.entries()) {
                    if (gnode && gnode.element === g) {
                        name = resolve(modelNode, gnode) || (modelNode && modelNode.name) || null;
                        break;
                    }
                }
            }
            if (!name) {
                name = (g.getAttribute("id") || "").replace(/^node-name-/, "");
            }
            if (!name) return;
            const partner = deps.findPartner(side, name);
            if (!partner) return;
            followLock = true;
            const other = side === "a" ? "netron-frame-b" : "netron-frame-a";
            netronFocusId(other, partner, true);
            setTimeout(() => { followLock = false; }, 400);
        }, true);
    });
}

export function netronWireShortcuts(frameId) {
    frameReady(frameId, () => {
        const doc = deps.$(frameId).contentDocument;
        if (!doc) return;
        if (!doc.__mtbxKeysWired) {
            doc.__mtbxKeysWired = true;
            doc.addEventListener("keydown", (e) => {
                if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
                    e.preventDefault();
                    deps.openPalette();
                } else if (e.key === "Escape") {
                    deps.closeModals();
                }
            });
        }
        if (!doc.__mtbxCtxWired) {
            doc.__mtbxCtxWired = true;
            doc.addEventListener("contextmenu", (e) => {
                e.preventDefault();
                const f = deps.$(frameId);
                if (!f) return;
                const r = f.getBoundingClientRect();
                deps.openContextMenu(r.left + e.clientX, r.top + e.clientY);
            });
            doc.addEventListener("mousedown", () => {
                deps.closeContextMenu();
            });
        }
    });
}

// Compare-mode tint entry: builds node/edge views from the DiffIR stored in
// deps.state.compare.diff and applies them to both viewer frames.
// Heatmaps and Diff mode are independent layers (dual-channel coexistence).
export function netronApplyDiffTint() {
    const cmp = deps.state.compare;
    if (!cmp.useNetronCompare || !cmp.diff) return;
    const heatMaps = deps.getCompareHeatMaps() || { a: {}, b: {} };
    const foldedA = new Set(), foldedB = new Set();
    const highlightedA = new Set(), highlightedB = new Set();
    const groups = (cmp.folding && cmp.folding.groups) || [];
    const foldedSet = cmp.foldedGroups instanceof Set ? cmp.foldedGroups : new Set();
    for (const g of groups) {
        if (foldedSet.has(g.group_id)) {
            for (const id of g.node_ids_a || []) foldedA.add(id);
            for (const id of g.node_ids_b || []) foldedB.add(id);
        }
        if (cmp.highlightedGroupId && cmp.highlightedGroupId === g.group_id) {
            for (const id of g.node_ids_a || []) highlightedA.add(id);
            for (const id of g.node_ids_b || []) highlightedB.add(id);
        }
    }
    if (!cmp.diffMode) {
        // diff mode off: clear diff tint/dim/borders but keep heatmap layer independent
        netronApplyDiffView("netron-frame-a", "a", {
            consistentNodes: new Set(), nodeKinds: {}, edgeKinds: {}, edgeKindsByPair: {},
            heatMap: heatMaps.a || {}, foldedNodes: new Set(), highlightedNodes: new Set(),
        });
        netronApplyDiffView("netron-frame-b", "b", {
            consistentNodes: new Set(), nodeKinds: {}, edgeKinds: {}, edgeKindsByPair: {},
            heatMap: heatMaps.b || {}, foldedNodes: new Set(), highlightedNodes: new Set(),
        });
        return;
    }
    const tintOn = deps.getLayer("layer-diff");
    const consistentA = new Set(), consistentB = new Set();
    const nodeKindsA = {}, nodeKindsB = {};
    const edgeKindsA = {}, edgeKindsB = {};
    const edgeKindsByPairA = {}, edgeKindsByPairB = {};
    for (const nd of cmp.diff.node_diffs) {
        if (nd.kind === "unchanged") {
            if (nd.a_node_id) consistentA.add(nd.a_node_id);
            if (nd.b_node_id) consistentB.add(nd.b_node_id);
            continue;
        }
        if (tintOn) {
            if (nd.a_node_id) nodeKindsA[nd.a_node_id] = nd.kind;
            if (nd.b_node_id) nodeKindsB[nd.b_node_id] = nd.kind;
        }
    }
    const recordEdge = (byTensor, byPair, e, kind) => {
        if (!e) return;
        const info = { kind };
        if (e.tensor && (!(e.tensor in byTensor) || byTensor[e.tensor].kind === "unchanged")) {
            byTensor[e.tensor] = info;
        }
        const pairKey = (e.src || "") + "\0" + (e.dst || "");
        const exactKey = pairKey + "\0" + (e.tensor || "");
        if (!(exactKey in byPair) || byPair[exactKey].kind === "unchanged") {
            byPair[exactKey] = info;
        }
        if (!(pairKey in byPair) || byPair[pairKey].kind === "unchanged") {
            byPair[pairKey] = info;
        }
    };
    for (const ed of cmp.diff.edge_diffs) {
        const aE = ed.a_edge, bE = ed.b_edge;
        if (ed.kind === "unchanged") {
            recordEdge(edgeKindsB, edgeKindsByPairB, bE, "unchanged");
            recordEdge(edgeKindsA, edgeKindsByPairA, aE, "unchanged");
            continue;
        }
        if (tintOn) {
            recordEdge(edgeKindsB, edgeKindsByPairB, bE, ed.kind);
            recordEdge(edgeKindsA, edgeKindsByPairA, aE, ed.kind);
        }
    }
    netronApplyDiffView("netron-frame-a", "a", {
        consistentNodes: consistentA, nodeKinds: nodeKindsA,
        edgeKinds: edgeKindsA, edgeKindsByPair: edgeKindsByPairA,
        heatMap: heatMaps.a || {}, foldedNodes: foldedA, highlightedNodes: highlightedA,
    });
    netronApplyDiffView("netron-frame-b", "b", {
        consistentNodes: consistentB, nodeKinds: nodeKindsB,
        edgeKinds: edgeKindsB, edgeKindsByPair: edgeKindsByPairB,
        heatMap: heatMaps.b || {}, foldedNodes: foldedB, highlightedNodes: highlightedB,
    });
}

export function netronFocusByName(nodeName) {
    frameReady("netron-frame", (w) => {
        const t = w.__view__._target;
        const resolve = buildNodeResolver(nodesMetaForSide("browse"));
        let fallback = null;
        for (const [modelNode, gnode] of t._table.entries()) {
            if (!gnode || gnode.class !== "graph-node") continue;
            if (resolve(modelNode, gnode) === nodeName) {
                t.scrollTo(t.select([modelNode], 'sidebar'));
                return;
            }
            if (!fallback && modelNode && modelNode.name === nodeName) {
                fallback = modelNode;
            }
        }
        if (fallback) {
            t.scrollTo(t.select([fallback], 'sidebar'));
            return;
        }
        deps.toast("该节点在 Netron 中无名称锚点（未命名节点）");
    });
}

export function bridgeError(frameId) {
    return frameOrWindowError(frameId);
}
