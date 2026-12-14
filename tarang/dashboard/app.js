// Tarang dashboard: one WebSocket message per tick -> 3D scene + panels.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const TOKEN = new URLSearchParams(location.search).get("token") || "";
const COCO = [[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
// MM-Fi uses a 17-joint H36M-style layout; draw generic limb chains that work for both.
const H36M = [[0,1],[1,2],[2,3],[0,4],[4,5],[5,6],[0,7],[7,8],[8,9],[9,10],[8,11],[11,12],[12,13],[8,14],[14,15],[15,16]];

// ---------------------------------------------------------------- three.js scene
const host = $("scene");
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
host.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0e1116);
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const sun = new THREE.DirectionalLight(0xffffff, 0.8); sun.position.set(3, 8, 5); scene.add(sun);

// room frame: x = width, y = depth, z = up  ->  three: x, z(depth), y(up)
const W = (p) => new THREE.Vector3(p[0], p[2] ?? 0, p[1]);
const groups = { room: new THREE.Group(), occ: new THREE.Group(), nodes: new THREE.Group(), links: new THREE.Group(),
  radar: new THREE.Group(), tracks: new THREE.Group(), truth: new THREE.Group(), walls: new THREE.Group() };
Object.values(groups).forEach((g) => scene.add(g));
const labels = [];
let roomKey = "";
let occTex = null, occMesh = null;

function resize() {
  const w = host.clientWidth, h = host.clientHeight;
  renderer.setSize(w, h); camera.aspect = w / Math.max(h, 1); camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function clear(g) { while (g.children.length) { const c = g.children.pop(); c.geometry?.dispose?.(); c.material?.dispose?.(); } }

function buildRoom(room) {
  clear(groups.room);
  const { width: w, depth: d, height: h } = room;
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(w, d), new THREE.MeshStandardMaterial({ color: 0x161b22 }));
  floor.rotation.x = -Math.PI / 2; floor.position.set(w / 2, -0.002, d / 2); groups.room.add(floor);
  const grid = new THREE.GridHelper(Math.max(w, d), Math.round(Math.max(w, d) * 2), 0x2a313c, 0x1c222b);
  grid.position.set(w / 2, 0, d / 2); groups.room.add(grid);
  for (const s of room.walls) {
    const a = new THREE.Vector2(s[0], s[1]), b = new THREE.Vector2(s[2], s[3]);
    const len = a.distanceTo(b); if (len < 1e-3) continue;
    const m = new THREE.Mesh(new THREE.BoxGeometry(len, h, 0.03),
      new THREE.MeshStandardMaterial({ color: 0x8b949e, transparent: true, opacity: 0.08, depthWrite: false }));
    m.position.set((s[0] + s[2]) / 2, h / 2, (s[1] + s[3]) / 2);
    m.rotation.y = -Math.atan2(s[3] - s[1], s[2] - s[0]); groups.room.add(m);
    const e = new THREE.LineSegments(new THREE.EdgesGeometry(m.geometry), new THREE.LineBasicMaterial({ color: 0x3a434f }));
    e.position.copy(m.position); e.rotation.copy(m.rotation); groups.room.add(e);
  }
  const m = Math.max(w, d); camera.position.set(w * 0.5, m * 1.25, d + m * 1.05); controls.target.set(w / 2, 0.3, d / 2 + 0.2);
}

function updateOcc(occ) {
  if (!occ) return;
  const [ny, nx] = occ.shape;
  if (!occTex || occTex.image.width !== nx || occTex.image.height !== ny) {
    clear(groups.occ);
    occTex = new THREE.DataTexture(new Uint8Array(nx * ny * 4), nx, ny, THREE.RGBAFormat);
    occTex.magFilter = THREE.LinearFilter;
    occMesh = new THREE.Mesh(new THREE.PlaneGeometry(nx * occ.cell_m, ny * occ.cell_m),
      new THREE.MeshBasicMaterial({ map: occTex, transparent: true, depthWrite: false }));
    occMesh.rotation.x = -Math.PI / 2; occMesh.scale.y = -1;
    occMesh.position.set(nx * occ.cell_m / 2, 0.005, ny * occ.cell_m / 2);
    groups.occ.add(occMesh);
  }
  const data = occTex.image.data;
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const v = occ.values[j][i], k = (j * nx + i) * 4;
    if (v < 0) { const hatch = ((i + j) % 4) < 2; data[k] = 42; data[k + 1] = 49; data[k + 2] = 60; data[k + 3] = hatch ? 110 : 0; continue; }
    const t = Math.max(0, Math.min(1, (v - 0.5) * 2.2));
    data[k] = 20 + 43 * t; data[k + 1] = 35 + 150 * t; data[k + 2] = 58 + 102 * t; data[k + 3] = 40 + 180 * t;
  }
  occTex.needsUpdate = true;
}

const NODE_COL = { wifi: 0x4aa3ff, radar: 0xf0883e, cellular: 0xbc8cff };
function updateNodes(nodes, links) {
  clear(groups.nodes); clear(groups.links);
  const pos = {};
  for (const n of nodes) {
    pos[n.id] = n.position;
    const m = new THREE.Mesh(new THREE.SphereGeometry(0.07, 16, 12), new THREE.MeshStandardMaterial({ color: NODE_COL[n.kind] ?? 0xffffff, emissive: NODE_COL[n.kind] ?? 0, emissiveIntensity: 0.4 }));
    m.position.copy(W(n.position)); groups.nodes.add(m);
    addLabel(n.id, n.position, "node");
    if (n.kind === "radar") {
      const yaw = (n.yaw_deg || 0) * Math.PI / 180, r = 1.2;
      const pts = [W(n.position)];
      for (const a of [-60, 60]) { const ang = yaw + a * Math.PI / 180; pts.push(W([n.position[0] + r * Math.cos(ang), n.position[1] + r * Math.sin(ang), n.position[2]])); }
      pts.push(W(n.position));
      groups.nodes.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0xf0883e, transparent: true, opacity: 0.5 })));
    }
  }
  if (!$("tgl-links").checked) return;
  for (const l of links) {
    if (!l.tx || !pos[l.tx] || !pos[l.rx]) continue;
    const mot = l.motion ?? 0, act = l.active;
    const col = !act ? 0x30363d : mot > 4 ? 0xd29922 : (l.presence ?? 0) > 6 ? 0x56d4dd : 0x4aa3ff;
    const g = new THREE.BufferGeometry().setFromPoints([W(pos[l.tx]), W(pos[l.rx])]);
    groups.links.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: act ? 0.75 : 0.3 })));
  }
}

function updateRadar(pts) {
  clear(groups.radar);
  if (!pts || !pts.length || !$("tgl-radar").checked) return;
  const pos = new Float32Array(pts.length * 3), col = new Float32Array(pts.length * 3);
  pts.forEach((p, i) => {
    const v = W(p); pos.set([v.x, v.y, v.z], i * 3);
    const mv = Math.min(1, Math.abs(p[3]) / 0.8);
    col.set(mv > 0.1 ? [1, 0.55 - 0.3 * mv, 0.2] : [0.55, 0.6, 0.7], i * 3);
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(pos, 3)); g.setAttribute("color", new THREE.BufferAttribute(col, 3));
  groups.radar.add(new THREE.Points(g, new THREE.PointsMaterial({ size: 0.045, vertexColors: true })));
}

function person(color, wire) {
  const g = new THREE.Group();
  const mat = wire ? new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.45 })
                   : new THREE.MeshStandardMaterial({ color, transparent: true, opacity: 0.85 });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(0.17, 0.2, 1.3, 16), mat); body.position.y = 0.65; g.add(body);
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.12, 16, 12), mat); head.position.y = 1.45; g.add(head);
  return g;
}

function updatePeople(tracks, truth) {
  clear(groups.tracks); clear(groups.truth);
  for (const t of tracks || []) {
    const p = person(0x3fb950, false); p.position.set(t.position[0], 0, t.position[1]); groups.tracks.add(p);
    const sig = Math.sqrt(Math.max(t.cov_trace, 1e-4) / 2);
    const ring = new THREE.Mesh(new THREE.RingGeometry(sig * 0.9, sig, 32), new THREE.MeshBasicMaterial({ color: 0x3fb950, transparent: true, opacity: 0.6, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.set(t.position[0], 0.01, t.position[1]); groups.tracks.add(ring);
    addLabel(`#${t.track_id} ${t.sources.map(s => s.split(":")[0]).join("+")}`, [t.position[0], t.position[1], 1.75], "track");
  }
  if (!$("tgl-truth").checked) return;
  for (const p of truth || []) {
    const g = person(0xe6edf3, true); g.position.set(p.position[0], 0, p.position[1]); groups.truth.add(g);
  }
}

function updateWalls(segs) {
  clear(groups.walls);
  for (const s of segs || []) {
    const len = Math.hypot(s[2] - s[0], s[3] - s[1]); if (len < 0.05) continue;
    const m = new THREE.Mesh(new THREE.BoxGeometry(len, 1.2, 0.04),
      new THREE.MeshBasicMaterial({ color: 0xff7b72, transparent: true, opacity: 0.22, depthWrite: false }));
    m.position.set((s[0] + s[2]) / 2, 0.6, (s[1] + s[3]) / 2); m.rotation.y = -Math.atan2(s[3] - s[1], s[2] - s[0]);
    groups.walls.add(m);
    const base = new THREE.BufferGeometry().setFromPoints([W([s[0], s[1], 0.02]), W([s[2], s[3], 0.02])]);
    groups.walls.add(new THREE.Line(base, new THREE.LineBasicMaterial({ color: 0xff7b72 })));
  }
}

// HTML labels projected onto the canvas
function addLabel(text, p, cls) { labels.push({ text, p, cls }); }
const labelLayer = document.createElement("div"); labelLayer.style.cssText = "position:absolute;inset:0;pointer-events:none;overflow:hidden"; host.appendChild(labelLayer);
function drawLabels() {
  labelLayer.innerHTML = "";
  const w = host.clientWidth, h = host.clientHeight;
  for (const l of labels) {
    const v = W(l.p).project(camera); if (v.z > 1) continue;
    const d = document.createElement("div"); d.className = "lbl"; d.textContent = l.text;
    d.style.left = `${(v.x * 0.5 + 0.5) * w}px`; d.style.top = `${(-v.y * 0.5 + 0.5) * h}px`;
    if (l.cls === "track") d.style.color = "#3fb950";
    labelLayer.appendChild(d);
  }
}

function animate() { controls.update(); renderer.render(scene, camera); drawLabels(); requestAnimationFrame(animate); }
resize(); animate();

// ---------------------------------------------------------------- 2D plots
function ctx(id) { const c = $(id); const x = c.getContext("2d"); return [c, x]; }
function viridis(t) { t = Math.max(0, Math.min(1, t)); const a = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const s = t * 4, i = Math.min(3, Math.floor(s)), f = s - i; return a[i].map((c, k) => Math.round(c + (a[i + 1][k] - c) * f)); }

function drawHeat(id, rows, vmin = 0, vmax = 1) {
  const [c, x] = ctx(id); if (!rows || !rows.length) return clearCv(id);
  const ny = rows.length, nx = rows[0].length, img = x.createImageData(nx, ny);
  for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const [r, g, b] = viridis((rows[j][i] - vmin) / (vmax - vmin)); const k = (j * nx + i) * 4;
    img.data[k] = r; img.data[k + 1] = g; img.data[k + 2] = b; img.data[k + 3] = 255;
  }
  const off = new OffscreenCanvas(nx, ny); off.getContext("2d").putImageData(img, 0, 0);
  x.imageSmoothingEnabled = false; x.clearRect(0, 0, c.width, c.height); x.drawImage(off, 0, 0, c.width, c.height);
}
function clearCv(id, msg) { const [c, x] = ctx(id); x.clearRect(0, 0, c.width, c.height); if (msg) { x.fillStyle = "#8b949e"; x.font = "12px system-ui"; x.fillText(msg, 10, 20); } }
function drawLine(id, xs, ys, { color = "#4aa3ff", ymin, ymax, xlabel } = {}) {
  const [c, x] = ctx(id); x.clearRect(0, 0, c.width, c.height);
  if (!ys || ys.length < 2) return;
  const lo = ymin ?? Math.min(...ys), hi = ymax ?? Math.max(...ys), span = (hi - lo) || 1;
  const x0 = xs ? xs[0] : 0, x1 = xs ? xs[xs.length - 1] : ys.length - 1;
  x.strokeStyle = "#2a313c"; x.beginPath(); x.moveTo(0, c.height - 14); x.lineTo(c.width, c.height - 14); x.stroke();
  x.strokeStyle = color; x.lineWidth = 1.6; x.beginPath();
  ys.forEach((y, i) => { const px = ((xs ? xs[i] : i) - x0) / ((x1 - x0) || 1) * (c.width - 8) + 4; const py = (c.height - 18) - (y - lo) / span * (c.height - 26) + 4; i ? x.lineTo(px, py) : x.moveTo(px, py); });
  x.stroke();
  x.fillStyle = "#8b949e"; x.font = "10px system-ui";
  x.fillText(`${lo.toFixed(1)}`, 4, c.height - 3); x.fillText(`${hi.toFixed(1)}`, 4, 10);
  if (xs) { x.fillText(`${x0.toFixed(1)}`, 26, c.height - 3); const t = `${x1.toFixed(1)}${xlabel ? " " + xlabel : ""}`; x.fillText(t, c.width - x.measureText(t).width - 4, c.height - 3); }
}

function drawPose(pose) {
  const info = $("pose-info");
  if (!pose) { clearCv("cv-pose-f", "no pose source: replay MM-Fi or load a model"); clearCv("cv-pose-s"); info.textContent = ""; return; }
  if (pose.error) { clearCv("cv-pose-f", pose.error); clearCv("cv-pose-s"); info.textContent = ""; return; }
  const sets = [];
  if (pose.hypotheses) pose.hypotheses.forEach((h) => sets.push([h, "rgba(74,163,255,.28)", 1]));
  if (pose.ground_truth) sets.push([pose.ground_truth, "#3fb950", 2]);
  if (pose.model !== "ground-truth") sets.push([pose.joints, "#4aa3ff", 2.4]);
  const all = sets.flatMap((s) => s[0]);
  // MM-Fi's joint order is not stated unambiguously: detect COCO (nose + eyes within ~15 cm) vs H36M.
  const ref = pose.ground_truth || pose.joints;
  const d = (a, b) => Math.hypot(ref[a][0] - ref[b][0], ref[a][1] - ref[b][1], ref[a][2] - ref[b][2]);
  const EDGES = (d(0, 1) < 0.15 && d(0, 2) < 0.15) ? COCO : H36M;
  for (const [id, ax] of [["cv-pose-f", 0], ["cv-pose-s", 2]]) {
    const [c, x] = ctx(id); x.clearRect(0, 0, c.width, c.height);
    const xs = all.map((p) => p[ax]), ys = all.map((p) => p[1]);
    const cx = (Math.min(...xs) + Math.max(...xs)) / 2, cy = (Math.min(...ys) + Math.max(...ys)) / 2;
    const span = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 0.5) * 1.15;
    const s = Math.min(c.width, c.height) / span;
    const P = (p) => [c.width / 2 + (p[ax] - cx) * s, c.height / 2 + (p[1] - cy) * s];  // MM-Fi y points down
    for (const [j, col, lw] of sets) {
      x.strokeStyle = col; x.lineWidth = lw; x.beginPath();
      for (const [a, b] of EDGES) { const pa = P(j[a]), pb = P(j[b]); x.moveTo(...pa); x.lineTo(...pb); }
      x.stroke();
    }
  }
  const parts = [`source: ${pose.pose_source}`, pose.provenance];
  if (pose.error_mm != null) parts.push(`error ${pose.error_mm.toFixed(0)} mm (avg ${pose.mean_error_mm.toFixed(0)})`);
  if (pose.spread_mm != null) parts.push(`spread ${pose.spread_mm.toFixed(0)} mm`);
  info.textContent = parts.join(" · ");
}

// ---------------------------------------------------------------- state -> UI
let lastLinks = "";
function render(m) {
  $("prov").innerHTML = (m.provenance || []).filter((p) => ["simulated", "replay", "live"].includes(p))
    .map((p) => `<span class="badge ${p}">${p.toUpperCase()}</span>`).join("");
  const rk = JSON.stringify(m.room);
  if (rk !== roomKey) { roomKey = rk; buildRoom(m.room); }
  labels.length = 0;
  groups.occ.visible = $("tgl-occ").checked; updateOcc(m.occupancy);
  updateNodes(m.nodes, m.links); updateRadar(m.radar_points); updatePeople(m.tracks, m.truth_people); updateWalls(m.walls_estimated);

  $("c-pres").textContent = m.presence ? "yes" : "no"; $("c-pres").style.color = m.presence ? "var(--good)" : "var(--muted)";
  $("c-pres-s").textContent = `conf ${(m.presence_conf ?? 0).toFixed(2)}`;
  $("c-mot").textContent = (m.motion_index ?? 0).toFixed(1);
  $("c-ppl").textContent = (m.tracks || []).length;
  $("c-ppl-s").textContent = (m.truth_people || []).length ? `sim truth: ${m.truth_people.length}` : "";
  const v = m.vitals || {};
  $("c-br").textContent = v.breathing_bpm ? `${v.breathing_bpm.toFixed(1)}` : "–";
  $("c-br-s").textContent = v.breathing_bpm ? `/min · conf ${v.breathing_conf}` :
    (!m.presence ? "" : (m.motion_index > 4 ? "needs stillness" : "collecting 20–30 s of stillness"));
  $("c-hr").textContent = v.heart_bpm ? `${v.heart_bpm.toFixed(0)}` : "–";
  $("c-hr-s").textContent = v.heart_bpm ? `/min · conf ${v.heart_conf}` : "low confidence";
  if (m.truth_people?.length && m.truth_people.some(p => p.still)) $("c-br-s").textContent += ` · truth ${m.truth_people.filter(p=>p.still).map(p => p.breathing_bpm.toFixed(1)).join("/")}`;
  const cell = m.cellular;
  $("c-cell").textContent = cell ? `${cell.power_dbfs.toFixed(1)}` : "–"; $("c-cell-s").textContent = cell ? `dBFS @ ${cell.center_mhz.toFixed(0)} MHz` : "no SDR";

  const cv = m.csi_view;
  if (cv) {
    $("csi-link").textContent = `${cv.link} · ${cv.grid} · ${cv.rate_hz} Hz`;
    drawHeat("cv-heat", cv.amp_heat, 0, 1.3);
    drawLine("cv-pdp", cv.pdp_m, cv.pdp, { ymin: 0, ymax: 1, xlabel: "m" });
    if (cv.doppler && cv.doppler.db) drawHeat("cv-dop", cv.doppler.db.slice().reverse(), -40, 0);   // rows: +v at top
  }
  drawPose(m.pose);
  if (cell) {
    drawLine("cv-cell-p", null, cell.power_hist, { color: "#bc8cff" });
    if (cell.doppler_hz && cell.doppler_hz.length > 1) drawLine("cv-cell-d", cell.doppler_hz, cell.doppler_db, { color: "#bc8cff", xlabel: "Hz" });
    $("cell-info").textContent = `${cell.sensor} · ${cell.provenance}`;
  } else { clearCv("cv-cell-p", "no cellular source"); clearCv("cv-cell-d"); }

  const lk = JSON.stringify((m.links || []).map(l => l.id));
  if (lk !== lastLinks) {
    lastLinks = lk; const sel = $("link-sel");
    sel.innerHTML = `<option value="">auto (most active)</option>` + (m.links || []).filter(l => l.active).map(l => `<option>${esc(l.id)}</option>`).join("");
  }
  $("links").querySelector("tbody").innerHTML = (m.links || []).map(l =>
    `<tr><td>${esc(l.id)}${l.unplaced ? " <span class='muted'>(not in config)</span>" : ""}</td><td>${esc(l.grid ?? "–")}</td><td class="num">${esc(l.rate_hz ?? "–")}</td>
     <td class="num" style="color:${(l.motion ?? 0) > 4 ? "var(--bad)" : "inherit"}">${esc(l.motion ?? "–")}</td><td class="num">${esc(l.presence ?? "–")}</td></tr>`).join("");
  const srcs = (m.stats?.sources || []).map(s => `${s.name} [${s.kind}, ${s.provenance}] frames=${s.frames} errors=${s.errors}${s.finished ? " (finished)" : ""}${s.last_error ? "\n   last error: " + s.last_error : ""}`);
  if (m.stats?.pose_model) srcs.push(`pose model: ${m.stats.pose_model}`);
  $("sources").textContent = srcs.join("\n");
}

// ---------------------------------------------------------------- connection + controls
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/scene${TOKEN ? "?token=" + encodeURIComponent(TOKEN) : ""}`);
  ws.onopen = () => { $("conn").textContent = "connected"; $("conn").className = "pill on"; };
  ws.onclose = () => { $("conn").textContent = "disconnected – retrying"; $("conn").className = "pill off"; setTimeout(connect, 1500); };
  ws.onmessage = (e) => { try { render(JSON.parse(e.data)); } catch (err) { console.error(err); } };
  $("link-sel").onchange = (e) => ws.readyState === 1 && ws.send(JSON.stringify({ cmd: "view", link: e.target.value || null }));
}
connect();
for (const id of ["tgl-occ", "tgl-radar", "tgl-truth", "tgl-links"]) $(id).onchange = () => {};

async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "content-type": "application/json", ...(TOKEN ? { "x-tarang-token": TOKEN } : {}) }, body: JSON.stringify(body ?? {}) });
  return [r.ok, await r.json()];
}
$("b-cal").onclick = async () => { const [ok] = await post("/api/v1/calibrate"); $("b-cal").textContent = ok ? "Calibrated ✓" : "Calibrate failed"; setTimeout(() => $("b-cal").textContent = "Calibrate (room empty)", 2500); };
let recording = false;
$("b-rec").onclick = async () => {
  const [ok, j] = await post(recording ? "/api/v1/record/stop" : "/api/v1/record/start");
  if (!ok) { $("rec-info").textContent = typeof j.detail === "string" ? j.detail : "failed"; return; }
  recording = !recording; $("b-rec").textContent = recording ? "Stop recording" : "Start recording";
  if (!ok) return;
  $("rec-info").textContent = recording ? `→ ${j.recording}` : `saved ${j.frames} frames to ${j.path}`;
};
$("b-add").onclick = async () => {
  let spec; try { spec = JSON.parse($("src-spec").value); } catch { $("src-msg").textContent = "invalid JSON"; return; }
  const [ok, j] = await post("/api/v1/sources", spec); $("src-msg").textContent = ok ? `started ${j.name}` : (j.detail || "failed");
};
