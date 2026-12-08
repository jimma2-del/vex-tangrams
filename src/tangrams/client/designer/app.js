// Target designer: drag the 7 pieces into a tangram (or load a pattern), send it to POST /api/plan,
//   and play back the sim's rearrangement.
// All coordinates are in sim units with +y UP (the 7 pieces assemble into a 4x4 square).

const DESIGN_VIEW = { x0: -8, x1: 8, y0: -6, y1: 6 }; // 16 x 12 units, matches the canvas' 4:3 aspect
const SNAP_DIST = 0.25; // units; corners/edges closer than this snap together
const OVERLAP_EPS = 0.03; // units; pieces may touch (or overlap by less than this) without counting as overlapping
const PHASE_LABELS = {
    "DISASSEMBLE": "Spreading out (outer pieces first)",
    "STAGE": "Turning + moving to its staging spot",
    "MOVE ASIDE": "Moving out of the way",
    "ASSEMBLE": "Assembling (center pieces first)",
};

// tidy starting spots for "Scatter pieces": large triangles in the top corners, the rest along the bottom
const SCATTER = [
    { x: -6.6, y: -4.8, a: 0 }, { x: -4.6, y: -4.8, a: 0 }, { x: -2.2, y: -4.9, a: 0 },
    { x: -6.8, y: 3.6, a: 0 }, { x: 6.8, y: 3.6, a: Math.PI / 2 },
    { x: 0.6, y: -4.6, a: 0 }, { x: 3.6, y: -4.6, a: 0 },
];

let config; // from GET /api/config
let pieces = []; // design: { x, y, a } per piece
let drawOrder = [0, 1, 2, 3, 4, 5, 6]; // last is on top
let selected = 0; // the piece the angle controls turn; something is always selected so they always work
let drag = null; // { i, dx, dy, rawX, rawY } while dragging
let hovered = null;

let result = null; // last POST /api/plan response
let lastFinal = null; // where the pieces ended up last time ({ pos, ang })
let playT = 0, playing = false, lastTick = 0;

const $ = id => document.getElementById(id);
const designCanvas = $("design"), simCanvas = $("sim");

/// GEOMETRY ///

function worldVerts(i, p) {
    const c = Math.cos(p.a), s = Math.sin(p.a);
    return config.vertices[i].map(([vx, vy]) => [p.x + vx * c - vy * s, p.y + vx * s + vy * c]);
}

function pointInPoly(pt, poly) {
    let sign = 0;
    for (let k = 0; k < poly.length; k++) {
        const [ax, ay] = poly[k], [bx, by] = poly[(k + 1) % poly.length];
        const cross = (bx - ax) * (pt[1] - ay) - (by - ay) * (pt[0] - ax);
        if (cross !== 0) {
            if (sign !== 0 && Math.sign(cross) !== sign) return false;
            sign = Math.sign(cross);
        }
    }
    return true;
}

// separating axis test; touching (or overlapping by less than `eps`) doesn't count
function overlaps(p1, p2, eps) {
    for (const poly of [p1, p2]) {
        for (let k = 0; k < poly.length; k++) {
            const [ax, ay] = poly[k], [bx, by] = poly[(k + 1) % poly.length];
            let nx = -(by - ay), ny = bx - ax;
            const len = Math.hypot(nx, ny);
            nx /= len; ny /= len;
            const proj = poly => poly.map(([x, y]) => x * nx + y * ny);
            const a = proj(p1), b = proj(p2);
            if (Math.max(...a) <= Math.min(...b) + eps || Math.max(...b) <= Math.min(...a) + eps) return false;
        }
    }
    return true;
}

function closestOnSegment(p, a, b) {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)));
    return [a[0] + t * dx, a[1] + t * dy];
}

// smallest shift that puts a corner of piece i on a corner (preferred) or edge of another piece, or on an edge of
//   piece i onto another piece's corner
function snapOffset(i) {
    const mine = worldVerts(i, pieces[i]);
    let best = null, bestScore = SNAP_DIST;
    const consider = (dx, dy, penalty) => {
        const score = Math.hypot(dx, dy) + penalty;
        if (score < bestScore) { bestScore = score; best = [dx, dy]; }
    };
    for (let j = 0; j < 7; j++) {
        if (j === i) continue;
        const theirs = worldVerts(j, pieces[j]);
        for (const a of mine) {
            for (const b of theirs) consider(b[0] - a[0], b[1] - a[1], 0);
            for (let k = 0; k < theirs.length; k++) {
                const q = closestOnSegment(a, theirs[k], theirs[(k + 1) % theirs.length]);
                consider(q[0] - a[0], q[1] - a[1], 0.05);
            }
        }
        for (const b of theirs) {
            for (let k = 0; k < mine.length; k++) {
                const q = closestOnSegment(b, mine[k], mine[(k + 1) % mine.length]);
                consider(b[0] - q[0], b[1] - q[1], 0.05);
            }
        }
    }
    return best || [0, 0];
}

function overlappingPieces() {
    const polys = pieces.map((p, i) => worldVerts(i, p));
    const bad = new Set();
    for (let i = 0; i < 7; i++)
        for (let j = i + 1; j < 7; j++)
            if (overlaps(polys[i], polys[j], OVERLAP_EPS)) { bad.add(i); bad.add(j); }
    return bad;
}

/// DRAWING ///

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

function fitCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

function makeView(canvas, v) {
    const s = canvas.width / (v.x1 - v.x0);
    return {
        s,
        px: ([x, y]) => [(x - v.x0) * s, (v.y1 - y) * s],
        world: (cx, cy) => {
            const r = canvas.getBoundingClientRect(), dpr = canvas.width / r.width;
            return [(cx - r.left) * dpr / s + v.x0, v.y1 - (cy - r.top) * dpr / s];
        },
    };
}

function drawGrid(ctx, canvas, view, v) {
    ctx.fillStyle = css("--board");
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = css("--grid");
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = Math.ceil(v.x0); x <= v.x1; x++) { const [px] = view.px([x, 0]); ctx.moveTo(px, 0); ctx.lineTo(px, canvas.height); }
    for (let y = Math.ceil(v.y0); y <= v.y1; y++) { const [, py] = view.px([0, y]); ctx.moveTo(0, py); ctx.lineTo(canvas.width, py); }
    ctx.stroke();
}

function tracePoly(ctx, view, poly) {
    ctx.beginPath();
    poly.forEach((pt, k) => { const [x, y] = view.px(pt); k ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.closePath();
}

function drawDesign() {
    fitCanvas(designCanvas);
    const ctx = designCanvas.getContext("2d"), view = makeView(designCanvas, DESIGN_VIEW);
    drawGrid(ctx, designCanvas, view, DESIGN_VIEW);

    const bad = overlappingPieces();
    const dpr = window.devicePixelRatio || 1;
    for (const i of drawOrder) {
        const poly = worldVerts(i, pieces[i]);
        tracePoly(ctx, view, poly);
        ctx.fillStyle = config.colors[i];
        ctx.globalAlpha = bad.has(i) ? 0.6 : 1;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.lineJoin = "round";
        if (bad.has(i)) { ctx.strokeStyle = css("--danger"); ctx.lineWidth = 3 * dpr; }
        else if (i === selected) { ctx.strokeStyle = css("--text"); ctx.lineWidth = 2.5 * dpr; }
        else { ctx.strokeStyle = css("--board"); ctx.lineWidth = 1.5 * dpr; }
        ctx.stroke();
    }

    const status = $("designStatus");
    status.textContent = bad.size ? "Some pieces overlap (outlined in red)."
        : `Selected: ${config.names[selected]} at ${angleDeg(pieces[selected].a).toFixed(1)}°`;
    status.classList.toggle("error", bad.size > 0);
    $("run").disabled = bad.size > 0 || $("run").dataset.busy === "1";
}

function simView() {
    const [[x0, y0], [x1, y1]] = config.bounds;
    return { x0, x1, y0, y1 };
}

function drawSim() {
    fitCanvas(simCanvas);
    const v = simView();
    const ctx = simCanvas.getContext("2d"), view = makeView(simCanvas, v);
    drawGrid(ctx, simCanvas, view, v);
    const dpr = window.devicePixelRatio || 1;

    if (result) { // target outlines
        ctx.setLineDash([5 * dpr, 4 * dpr]);
        ctx.lineWidth = 1.5 * dpr;
        for (let i = 0; i < 7; i++) {
            tracePoly(ctx, view, worldVerts(i, { x: result.target.pos[i][0], y: result.target.pos[i][1], a: result.target.ang[i] }));
            ctx.strokeStyle = config.colors[i];
            ctx.stroke();
        }
        ctx.setLineDash([]);
    }

    const layout = currentLayout();
    for (let i = 0; i < 7; i++) {
        tracePoly(ctx, view, worldVerts(i, layout[i]));
        ctx.fillStyle = config.colors[i];
        ctx.fill();
        ctx.strokeStyle = css("--board");
        ctx.lineWidth = 1 * dpr;
        ctx.stroke();
    }
}

/// PLAYBACK ///

function currentLayout() {
    const toPieces = f => f.pos.map(([x, y], i) => ({ x, y, a: f.ang[i] }));
    if (!result) return toPieces(lastFinal || config.start);

    const frames = result.frames;
    const t = playT / config.dt;
    const k = Math.max(0, Math.min(Math.floor(t), frames.length - 1)), k2 = Math.min(k + 1, frames.length - 1), u = t - k;
    const a = frames[k], b = frames[k2];
    return a.pos.map(([x, y], i) => ({
        x: x + (b.pos[i][0] - x) * u, y: y + (b.pos[i][1] - y) * u, a: a.ang[i] + (b.ang[i] - a.ang[i]) * u,
    }));
}

function updatePlaybackLabels() {
    if (!result) return;
    const k = Math.min(Math.floor(playT / config.dt), result.frames.length - 1);
    const phase = result.phases.filter(p => p.start <= k).pop() || result.phases[0];
    $("phase").textContent = PHASE_LABELS[phase.name] + (phase.piece !== null ? `: ${config.names[phase.piece]}` : "");
    const total = (result.frames.length - 1) * config.dt;
    $("clock").textContent = `${playT.toFixed(1)} s / ${total.toFixed(1)} s sim time`;
    $("scrub").value = k;
}

function tick(now) {
    if (!playing) return;
    const total = (result.frames.length - 1) * config.dt;
    // rAF timestamps can be slightly older than the performance.now() taken when play started
    playT = Math.min(total, playT + Math.max(0, now - lastTick) / 1000 * Number($("speed").value));
    lastTick = now;
    if (playT >= total) setPlaying(false);
    updatePlaybackLabels();
    drawSim();
    if (playing) requestAnimationFrame(tick);
}

function setPlaying(on) {
    if (on && playT >= (result.frames.length - 1) * config.dt) playT = 0; // replay from the start
    playing = on;
    $("play").textContent = on ? "Pause" : "Play";
    if (on) { lastTick = performance.now(); requestAnimationFrame(tick); }
}

/// ACTIONS ///

function bringToFront(i) { drawOrder = drawOrder.filter(j => j !== i).concat(i); }

// angle in degrees, counterclockwise, wrapped to [0, 360)
function angleDeg(a) { return ((a * 180 / Math.PI) % 360 + 360) % 360; }

// snaps the selected piece onto nearby corners/edges after turning it to `rad`
function setSelectedAngle(rad) {
    const p = pieces[selected];
    p.a = rad;
    const [dx, dy] = snapOffset(selected);
    p.x += dx; p.y += dy;
    drawDesign();
}

// how far one rotate turns a piece, in degrees (from the "Rotate by" box / slider)
function rotAmount() {
    const deg = Number($("rotAmount").value);
    return Number.isFinite(deg) && deg > 0 ? deg : 45;
}

// keeps the "Rotate by" box and slider showing the same amount; `from` is the one the user changed
function syncRotAmount(from) {
    if (from === $("rotSlider")) $("rotAmount").value = $("rotSlider").value;
    else $("rotSlider").value = Math.min(180, Math.max(1, rotAmount()));
}

// dir: +1 counterclockwise (left), -1 clockwise (right)
function rotateSelected(dir) {
    setSelectedAngle(pieces[selected].a + dir * rotAmount() * Math.PI / 180);
}

function loadLayout(layout) {
    pieces = layout.map(p => ({ ...p }));
    drawDesign();
}

// parses a response, turning HTTP errors (JSON or not, e.g. a plain "Internal Server Error") into readable messages
async function readJson(res) {
    const text = await res.text();
    let data;
    try { data = JSON.parse(text); }
    catch { throw new Error(`Server error ${res.status}: ${text.slice(0, 200) || res.statusText}`); }
    if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
    return data;
}

async function runPlan() {
    const btn = $("run"), status = $("simStatus");
    btn.dataset.busy = "1";
    btn.disabled = true;
    btn.textContent = "Planning…";
    status.classList.remove("error");
    status.textContent = "Planning and simulating. This takes about 10–20 s (longer the first time while JAX compiles).";
    try {
        const body = {
            polygons: pieces.map((p, i) => worldVerts(i, p)),
            start: $("chain").checked ? lastFinal : null,
        };
        const res = await fetch("/api/plan", {
            method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
        });
        const data = await readJson(res);

        result = data;
        lastFinal = data.frames[data.frames.length - 1];
        playT = 0;
        $("scrub").max = data.frames.length - 1;
        $("scrub").disabled = $("play").disabled = false;
        status.textContent = `Done: ${data.phases.filter(p => p.piece !== null).length} single-piece moves, `
            + `${((data.frames.length - 1) * config.dt).toFixed(0)} s of sim time. Dashed outlines show the target.`;
        updatePlaybackLabels();
        setPlaying(true);
    } catch (e) {
        status.textContent = e.message;
        status.classList.add("error");
    } finally {
        btn.dataset.busy = "0";
        btn.textContent = "Run in sim";
        drawDesign();
    }
}

/// EVENTS ///

function hitTest(pt) {
    for (let k = drawOrder.length - 1; k >= 0; k--) {
        const i = drawOrder[k];
        if (pointInPoly(pt, worldVerts(i, pieces[i]))) return i;
    }
    return null;
}

function setupDesignEvents() {
    const view = () => makeView(designCanvas, DESIGN_VIEW);
    const clamp = ([x, y]) => [Math.max(DESIGN_VIEW.x0, Math.min(DESIGN_VIEW.x1, x)), Math.max(DESIGN_VIEW.y0, Math.min(DESIGN_VIEW.y1, y))];

    designCanvas.addEventListener("pointerdown", e => {
        const pt = view().world(e.clientX, e.clientY);
        const i = hitTest(pt);
        if (i !== null) { // clicking empty board keeps the current selection
            selected = i;
            bringToFront(i);
            drag = { i, dx: pieces[i].x - pt[0], dy: pieces[i].y - pt[1] };
            designCanvas.setPointerCapture(e.pointerId);
        }
        drawDesign();
    });

    designCanvas.addEventListener("pointermove", e => {
        const pt = clamp(view().world(e.clientX, e.clientY));
        if (!drag) {
            hovered = hitTest(pt);
            designCanvas.style.cursor = hovered !== null ? "grab" : "default";
            return;
        }
        const p = pieces[drag.i];
        p.x = pt[0] + drag.dx; p.y = pt[1] + drag.dy; // unsnapped position follows the pointer...
        const [sx, sy] = snapOffset(drag.i); // ...then snaps for display
        p.x += sx; p.y += sy;
        designCanvas.style.cursor = "grabbing";
        drawDesign();
    });

    const endDrag = () => { drag = null; designCanvas.style.cursor = "default"; };
    designCanvas.addEventListener("pointerup", endDrag);
    designCanvas.addEventListener("pointercancel", endDrag);

    designCanvas.addEventListener("wheel", e => {
        if (hovered === null) return; // over empty board the page scrolls as usual
        e.preventDefault();
        selected = hovered;
        rotateSelected(e.deltaY > 0 ? -1 : 1);
    }, { passive: false });

    window.addEventListener("keydown", e => {
        if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
        const key = e.key.toLowerCase();
        if (key === "q") rotateSelected(1);
        if (key === "e" || key === "r") rotateSelected(-1);
    });

    $("rotLeft").addEventListener("click", () => rotateSelected(1));
    $("rotRight").addEventListener("click", () => rotateSelected(-1));
    $("rotAmount").addEventListener("input", e => syncRotAmount(e.target));
    $("rotSlider").addEventListener("input", e => syncRotAmount(e.target));
    $("scatter").addEventListener("click", () => { $("preset").value = ""; loadLayout(SCATTER); updatePatternButtons(); });
    $("preset").addEventListener("change", e => {
        const p = patternLayout(e.target.value);
        if (p) loadLayout(p.pos.map(([x, y], i) => ({ x, y, a: p.ang[i] })));
        updatePatternButtons();
    });
    $("savePattern").addEventListener("click", savePattern);
    $("deletePattern").addEventListener("click", deletePattern);
}

/// PATTERNS ///
// option values are "builtin:<name>" or "saved:<name>"; designs only become saved patterns when the user asks

function patternLayout(value) {
    const [kind, ...rest] = value.split(":");
    const name = rest.join(":");
    return kind === "builtin" ? config.presets[name] : kind === "saved" ? config.saved[name] : null;
}

function fillPatternMenu(selectValue = "") {
    const menu = $("preset");
    menu.replaceChildren(new Option("Choose a pattern…", ""));
    const group = (label, kind, names) => {
        if (!names.length) return;
        const g = document.createElement("optgroup");
        g.label = label;
        for (const name of names) g.append(new Option(name, `${kind}:${name}`));
        menu.append(g);
    };
    group("Built-in", "builtin", Object.keys(config.presets));
    group("Saved", "saved", Object.keys(config.saved));
    menu.value = selectValue;
    updatePatternButtons();
}

function updatePatternButtons() {
    $("deletePattern").disabled = !$("preset").value.startsWith("saved:");
}

function patternStatus(text, error = false) {
    $("patternStatus").textContent = text;
    $("patternStatus").classList.toggle("error", error);
}

async function savePattern() {
    if (overlappingPieces().size) return patternStatus("Fix the overlapping pieces before saving.", true);
    const current = $("preset").value.startsWith("saved:") ? $("preset").value.slice(6) : "";
    const name = (prompt("Name for this pattern:", current) || "").trim();
    if (!name) return;
    if (config.saved[name] && name !== current && !confirm(`Replace the saved pattern "${name}"?`)) return;

    const res = await fetch("/api/patterns", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, polygons: pieces.map((p, i) => worldVerts(i, p)) }),
    });
    let data;
    try { data = await readJson(res); } catch (e) { return patternStatus(e.message, true); }
    config.saved[data.name] = data.layout;
    fillPatternMenu(`saved:${data.name}`);
    patternStatus(`Saved "${data.name}".`);
}

async function deletePattern() {
    const name = $("preset").value.slice(6);
    if (!confirm(`Delete the saved pattern "${name}"?`)) return;
    const res = await fetch(`/api/patterns/${encodeURIComponent(name)}`, { method: "DELETE" });
    try { await readJson(res); } catch (e) { return patternStatus(e.message, true); }
    delete config.saved[name];
    fillPatternMenu();
    patternStatus(`Deleted "${name}".`);
}

function setupSimEvents() {
    $("run").addEventListener("click", runPlan);
    $("play").addEventListener("click", () => setPlaying(!playing));
    $("scrub").addEventListener("input", e => {
        setPlaying(false);
        playT = Number(e.target.value) * config.dt;
        updatePlaybackLabels();
        drawSim();
    });
    $("chain").addEventListener("change", () => { if (!result) drawSim(); });
}

async function main() {
    config = await (await fetch("/api/config")).json();
    fillPatternMenu();
    pieces = SCATTER.map(p => ({ ...p }));

    setupDesignEvents();
    setupSimEvents();
    const redraw = () => { drawDesign(); drawSim(); };
    window.addEventListener("resize", redraw);
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
    redraw();
}

main().catch(e => { $("simStatus").textContent = `Couldn't load /api/config: ${e.message}`; $("simStatus").classList.add("error"); });
