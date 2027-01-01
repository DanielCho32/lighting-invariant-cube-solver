import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// ============================================================================
// 1. Polished 3D Rubik's Cube Engine (Three.js — Black Borders + Rounded Stickers)
// ============================================================================
const FACE_HEX = {
  U: 0xf8fafc, // White  (+Y)
  R: 0xe11d2e, // Red    (+X)
  F: 0x16a34a, // Green  (+Z)
  D: 0xfacc15, // Yellow (-Y)
  L: 0xf97316, // Orange (-X)
  B: 0x2563eb, // Blue   (-Z)
};
const BODY_HEX = 0x0b0d11;
const SOLVED_FACELETS = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB";

// Exact Kociemba facelet -> 3D (x, y, z, sideKey) mapping
function buildStickerMap() {
  const map = new Array(54);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const idx = r * 3 + c;
      map[0 + idx]  = { x: c - 1, y: 1,     z: r - 1, side: "U" };
      map[9 + idx]  = { x: 1,     y: 1 - r, z: 1 - c, side: "R" };
      map[18 + idx] = { x: c - 1, y: 1 - r, z: 1,     side: "F" };
      map[27 + idx] = { x: c - 1, y: -1,    z: 1 - r, side: "D" };
      map[36 + idx] = { x: -1,    y: 1 - r, z: c - 1, side: "L" };
      map[45 + idx] = { x: 1 - c, y: 1 - r, z: -1,    side: "B" };
    }
  }
  return map;
}
const STICKER_MAP = buildStickerMap();

// Exact right-handed Three.js rotation axis & clockwise angle for each face
const MOVE_ROT_SPEC = {
  U: { axis: "y", layer: 1,  angle: -Math.PI / 2 },
  D: { axis: "y", layer: -1, angle: Math.PI / 2 },
  R: { axis: "x", layer: 1,  angle: -Math.PI / 2 },
  L: { axis: "x", layer: -1, angle: Math.PI / 2 },
  F: { axis: "z", layer: 1,  angle: -Math.PI / 2 },
  B: { axis: "z", layer: -1, angle: Math.PI / 2 },
};

// Local placement & orientation for each inset rounded sticker on a 0.96 cubie
const STICKER_TRANSFORMS = {
  U: { pos: [0, 0.483, 0],  rot: [-Math.PI / 2, 0, 0] },
  D: { pos: [0, -0.483, 0], rot: [Math.PI / 2, 0, 0] },
  F: { pos: [0, 0, 0.483],  rot: [0, 0, 0] },
  B: { pos: [0, 0, -0.483], rot: [0, Math.PI, 0] },
  R: { pos: [0.483, 0, 0],  rot: [0, Math.PI / 2, 0] },
  L: { pos: [-0.483, 0, 0], rot: [0, -Math.PI / 2, 0] },
};

function createRoundedStickerGeometry(size = 0.78, radius = 0.11) {
  const s = size / 2;
  const r = Math.min(radius, s * 0.45);
  const shape = new THREE.Shape();
  shape.moveTo(-s + r, -s);
  shape.lineTo(s - r, -s);
  shape.quadraticCurveTo(s, -s, s, -s + r);
  shape.lineTo(s, s - r);
  shape.quadraticCurveTo(s, s, s - r, s);
  shape.lineTo(-s + r, s);
  shape.quadraticCurveTo(-s, s, -s, s - r);
  shape.lineTo(-s, -s + r);
  shape.quadraticCurveTo(-s, -s, -s + r, -s);
  return new THREE.ShapeGeometry(shape, 8);
}

class RubiksCube3D {
  constructor(container) {
    this.container = container;
    this.scene = new THREE.Scene();
    const w = container.clientWidth || 500;
    const h = container.clientHeight || 360;

    this.camera = new THREE.PerspectiveCamera(38, w / h, 0.1, 100);
    this.camera.position.set(4.8, 3.9, 5.6);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.07;
    this.controls.enablePan = false;
    this.controls.minDistance = 4.6;
    this.controls.maxDistance = 11;

    // Soft studio 3-point lighting for glossy speedcube look
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.72));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(6, 10, 8);
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight(0xc7d2fe, 0.55);
    fillLight.position.set(-7, 3, -5);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight(0xfef3c7, 0.35);
    rimLight.position.set(2, -8, -4);
    this.scene.add(rimLight);

    // Subtle soft glow disc under floating cube
    const shadowGeom = new THREE.CircleGeometry(2.1, 36);
    const shadowMat = new THREE.MeshBasicMaterial({
      color: 0x000000,
      transparent: true,
      opacity: 0.28,
    });
    const shadowDisc = new THREE.Mesh(shadowGeom, shadowMat);
    shadowDisc.rotation.x = -Math.PI / 2;
    shadowDisc.position.y = -2.25;
    this.scene.add(shadowDisc);

    this.floatGroup = new THREE.Group();
    this.scene.add(this.floatGroup);

    this.rootGroup = new THREE.Group();
    this.floatGroup.add(this.rootGroup);
    this.pivot = new THREE.Group();
    this.rootGroup.add(this.pivot);

    this.cubies = [];
    this.animating = false;
    this.startClock = performance.now();
    this._buildCubies();
    this.applyFacelets(SOLVED_FACELETS);

    window.addEventListener("resize", () => this._onResize());
    this._loop();
  }

  _buildCubies() {
    const bodyGeom = new THREE.BoxGeometry(0.955, 0.955, 0.955);
    const bodyMat = new THREE.MeshPhysicalMaterial({
      color: BODY_HEX,
      roughness: 0.26,
      metalness: 0.08,
      clearcoat: 0.45,
      clearcoatRoughness: 0.2,
    });
    const stickerGeom = createRoundedStickerGeometry(0.79, 0.11);

    for (let x = -1; x <= 1; x++) {
      for (let y = -1; y <= 1; y++) {
        for (let z = -1; z <= 1; z++) {
          const cubieGroup = new THREE.Group();
          cubieGroup.position.set(x, y, z);

          const bodyMesh = new THREE.Mesh(bodyGeom, bodyMat);
          cubieGroup.add(bodyMesh);

          const stickers = {};
          const exposedSides = [];
          if (y === 1) exposedSides.push("U");
          if (y === -1) exposedSides.push("D");
          if (x === 1) exposedSides.push("R");
          if (x === -1) exposedSides.push("L");
          if (z === 1) exposedSides.push("F");
          if (z === -1) exposedSides.push("B");

          for (const side of exposedSides) {
            const sMat = new THREE.MeshPhysicalMaterial({
              color: BODY_HEX,
              roughness: 0.18,
              metalness: 0.02,
              clearcoat: 0.72,
              clearcoatRoughness: 0.14,
            });
            const sMesh = new THREE.Mesh(stickerGeom, sMat);
            const tf = STICKER_TRANSFORMS[side];
            sMesh.position.set(...tf.pos);
            sMesh.rotation.set(...tf.rot);
            cubieGroup.add(sMesh);
            stickers[side] = sMesh;
          }

          cubieGroup.userData = { gx: x, gy: y, gz: z, stickers };
          this.rootGroup.add(cubieGroup);
          this.cubies.push(cubieGroup);
        }
      }
    }
  }

  applyFacelets(facelets) {
    this.pivot.rotation.set(0, 0, 0);
    for (const c of this.cubies) {
      if (c.parent === this.pivot) {
        this.rootGroup.attach(c);
      }
      c.position.set(c.userData.gx, c.userData.gy, c.userData.gz);
      c.rotation.set(0, 0, 0);
      for (const sMesh of Object.values(c.userData.stickers)) {
        sMesh.material.emissive.setHex(0x000000);
        sMesh.material.emissiveIntensity = 0.0;
      }
    }

    const byCoord = new Map();
    for (const c of this.cubies) {
      byCoord.set(`${c.userData.gx},${c.userData.gy},${c.userData.gz}`, c);
    }

    for (let i = 0; i < 54; i++) {
      const ch = facelets[i];
      const info = STICKER_MAP[i];
      const cubie = byCoord.get(`${info.x},${info.y},${info.z}`);
      if (cubie && cubie.userData.stickers[info.side] && FACE_HEX[ch] !== undefined) {
        cubie.userData.stickers[info.side].material.color.setHex(FACE_HEX[ch]);
      }
    }
  }

  animateMove(notation, speed = 1.0, finalFacelets = null) {
    if (this.animating) return Promise.resolve();
    const face = notation[0];
    const spec = MOVE_ROT_SPEC[face];
    if (!spec) return Promise.resolve();

    const isDouble = notation.endsWith("2");
    let targetAngle = spec.angle;
    if (notation.endsWith("'")) targetAngle = -spec.angle;
    else if (isDouble) targetAngle = spec.angle * 2;

    const axisCoord = spec.axis === "x" ? "gx" : spec.axis === "y" ? "gy" : "gz";
    const layerCubies = this.cubies.filter((c) => c.userData[axisCoord] === spec.layer);

    for (const c of layerCubies) {
      for (const sMesh of Object.values(c.userData.stickers)) {
        sMesh.material.emissive.setHex(0xffffff);
        sMesh.material.emissiveIntensity = 0.14;
      }
      this.pivot.attach(c);
    }

    this.animating = true;
    // Smooth, readable pacing — double turns (180 deg) are noticeably slower (~1.05s at 1x)
    const durationMs = (isDouble ? 1050 : 580) / Math.max(speed, 0.3);
    const startTime = performance.now();

    return new Promise((resolve) => {
      const step = (now) => {
        const t = Math.min(1, (now - startTime) / durationMs);
        // Silky easeInOutQuart curve for crisp magnetic start/stop feel
        const ease = t < 0.5 ? 8 * t * t * t * t : 1 - Math.pow(-2 * t + 2, 4) / 2;
        this.pivot.rotation[spec.axis] = targetAngle * ease;

        // Fade highlight smoothly back down near end of turn
        const glow = 0.14 * Math.sin(Math.PI * t);
        for (const c of layerCubies) {
          for (const sMesh of Object.values(c.userData.stickers)) {
            sMesh.material.emissiveIntensity = glow;
          }
        }

        if (t < 1) {
          requestAnimationFrame(step);
        } else {
          this.animating = false;
          if (finalFacelets) {
            this.applyFacelets(finalFacelets);
          }
          resolve();
        }
      };
      requestAnimationFrame(step);
    });
  }

  _onResize() {
    const w = this.container.clientWidth || 500;
    const h = this.container.clientHeight || 360;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _loop() {
    requestAnimationFrame(() => this._loop());
    // Gentle floating hover when idle
    if (!this.animating) {
      const elapsed = (performance.now() - this.startClock) * 0.0016;
      this.floatGroup.position.y = Math.sin(elapsed) * 0.06;
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}

// ============================================================================
// 2. Pleasant Web Audio Chime
// ============================================================================
function playChime(freq = 660, duration = 0.12) {
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + duration);
  } catch (_) {}
}

// ============================================================================
// 3. Hands-Free Auto-Scanner with Real Cube-Grid Detection & Duplicate Guard
// ============================================================================
const video = document.getElementById("webcam");
const overlay = document.getElementById("overlay-canvas");
const octx = overlay.getContext("2d");
const flashOverlay = document.getElementById("flash-overlay");
const statusBanner = document.getElementById("status-banner");
const scanCounter = document.getElementById("scan-counter");
const modelBadge = document.getElementById("model-badge");
const solveMeta = document.getElementById("solve-meta");
const diagnosticBox = document.getElementById("diagnostic-box");
const unsolvableBanner = document.getElementById("unsolvable-banner");

const autoToggle = document.getElementById("auto-capture-toggle");
const btnManualSnap = document.getElementById("btn-manual-snap");
const btnUndo = document.getElementById("btn-undo");
const btnReset = document.getElementById("btn-reset");
const btnDemoCube = document.getElementById("btn-demo-cube");

const stepLabel = document.getElementById("step-label");
const moveBadge = document.getElementById("move-badge");
const stepDescription = document.getElementById("step-description");
const btnPrev = document.getElementById("btn-prev");
const btnReplay = document.getElementById("btn-replay");
const btnPlay = document.getElementById("btn-play");
const btnNext = document.getElementById("btn-next");
const speedSlider = document.getElementById("speed-slider");
const moveTimeline = document.getElementById("move-timeline");

const cube3D = new RubiksCube3D(document.getElementById("cube-3d-container"));

const sampleCanvas = document.createElement("canvas");
sampleCanvas.width = 180;
sampleCanvas.height = 180;
const sctx = sampleCanvas.getContext("2d", { willReadFrequently: true });

const state = {
  capturedFaces: [],      // Array of { rgb_medians, center_rgb, tentative_color, sig }
  rescanTargetIdx: null,
  rescanTargetColor: null,
  retryCounts: {},
  capturingBurst: false,
  cooldownUntil: 0,
  prevSig: null,
  steadyFrames: 0,
  requiredSteadyFrames: 7, // ~0.55s at 12.5 Hz

  moves: [],
  stepStates: [],
  currentStep: 0,
  playing: false,
};

function getRoiRect(w, h) {
  const size = Math.floor((Math.min(w, h) * 0.56) / 3) * 3;
  return { x: Math.floor((w - size) / 2), y: Math.floor((h - size) / 2), size };
}

function median(arr) {
  if (!arr.length) return 0;
  const sorted = arr.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/**
 * Sample the unmirrored 180x180 ROI and check whether an actual stickered 3x3 cube
 * face is aligned inside the grid (rejecting human faces, hands, and room walls).
 */
function analyzeRoiFrame() {
  if (!video.videoWidth || !video.videoHeight) return null;
  const roi = getRoiRect(video.videoWidth, video.videoHeight);
  sctx.drawImage(video, roi.x, roi.y, roi.size, roi.size, 0, 0, 180, 180);
  const data = sctx.getImageData(0, 0, 180, 180).data;

  // 1. Sample 9 cell interiors (RGB means + grayscale uniformity)
  const cellMeans = [];
  const innerLums = [];
  const cellStds = [];

  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let sr = 0, sg = 0, sb = 0, cnt = 0;
      const lums = [];
      const x1 = c * 60 + 18, x2 = c * 60 + 42;
      const y1 = r * 60 + 18, y2 = r * 60 + 42;
      for (let y = y1; y < y2; y += 2) {
        for (let x = x1; x < x2; x += 2) {
          const p = (y * 180 + x) * 4;
          const R = data[p], G = data[p + 1], B = data[p + 2];
          sr += R; sg += G; sb += B;
          const lum = 0.299 * R + 0.587 * G + 0.114 * B;
          lums.push(lum);
          innerLums.push(lum);
          cnt++;
        }
      }
      cellMeans.push([sr / cnt, sg / cnt, sb / cnt]);
      if (!(r === 1 && c === 1)) {
        const meanL = lums.reduce((a, b) => a + b, 0) / lums.length;
        const varL = lums.reduce((a, b) => a + (b - meanL) ** 2, 0) / lums.length;
        cellStds.push(Math.sqrt(varL));
      }
    }
  }

  // 2. Sample dark plastic seam lines at x = 60, 120 and y = 60, 120
  const seamLums = [];
  for (const pos of [60, 120]) {
    for (let d = -2; d <= 2; d += 2) {
      for (let k = 8; k < 172; k += 4) {
        const pH = ((pos + d) * 180 + k) * 4;
        seamLums.push(0.299 * data[pH] + 0.587 * data[pH + 1] + 0.114 * data[pH + 2]);
        const pV = (k * 180 + (pos + d)) * 4;
        seamLums.push(0.299 * data[pV] + 0.587 * data[pV + 1] + 0.114 * data[pV + 2]);
      }
    }
  }

  const innerMed = median(innerLums);
  const seamMed = median(seamLums);
  const seamRatio = seamMed / Math.max(innerMed, 1.0);
  const medStd = median(cellStds);

  // Calibrated on real neutral + dim cube scans (seamRatio <= 0.72, medStd <= 10.5)
  const hasCubeGrid = innerMed >= 18 && seamRatio <= 0.74 && medStd <= 11.0;

  return { sig: cellMeans, hasCubeGrid, seamRatio, medStd };
}

function sigDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < 9; i++) {
    const dr = a[i][0] - b[i][0];
    const dg = a[i][1] - b[i][1];
    const db = a[i][2] - b[i][2];
    sum += Math.sqrt(dr * dr + dg * dg + db * db);
  }
  return sum / 9;
}

function looksLikeDuplicateFace(sig) {
  if (state.rescanTargetIdx !== null) return false;
  for (const f of state.capturedFaces) {
    if (sigDistance(sig, f.sig) < 20.0) return true;
  }
  return false;
}

function drawOverlay(progress, hasCubeGrid) {
  if (!video.videoWidth) return;
  if (overlay.width !== video.videoWidth || overlay.height !== video.videoHeight) {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
  }
  const w = overlay.width;
  const h = overlay.height;
  octx.clearRect(0, 0, w, h);

  const roi = getRoiRect(w, h);
  const cs = roi.size / 3;

  octx.fillStyle = "rgba(0, 0, 0, 0.34)";
  octx.fillRect(0, 0, w, roi.y);
  octx.fillRect(0, roi.y + roi.size, w, h - (roi.y + roi.size));
  octx.fillRect(0, roi.y, roi.x, roi.size);
  octx.fillRect(roi.x + roi.size, roi.y, w - (roi.x + roi.size), roi.size);

  octx.lineWidth = progress > 0 ? 4 : 2;
  octx.strokeStyle =
    progress > 0.05 ? "#22c55e" : hasCubeGrid ? "#60a5fa" : "rgba(255,255,255,0.65)";
  octx.strokeRect(roi.x, roi.y, roi.size, roi.size);

  if (progress > 0) {
    octx.fillStyle = "#22c55e";
    octx.fillRect(roi.x, roi.y - 8, roi.size * Math.min(1, progress), 6);
  }

  octx.lineWidth = 1;
  octx.strokeStyle = "rgba(255,255,255,0.42)";
  for (const i of [1, 2]) {
    octx.beginPath();
    octx.moveTo(roi.x + i * cs, roi.y);
    octx.lineTo(roi.x + i * cs, roi.y + roi.size);
    octx.stroke();

    octx.beginPath();
    octx.moveTo(roi.x, roi.y + i * cs);
    octx.lineTo(roi.x + roi.size, roi.y + i * cs);
    octx.stroke();
  }
}

async function captureBurstAndExtract(isAuto = false) {
  if (state.capturingBurst || !video.videoWidth) return;
  if (state.capturedFaces.length >= 6 && state.rescanTargetIdx === null) return;

  state.capturingBurst = true;
  statusBanner.textContent = "Capturing burst...";

  try {
    const roi = getRoiRect(video.videoWidth, video.videoHeight);
    const frames = [];
    for (let i = 0; i < 6; i++) {
      sctx.drawImage(video, roi.x, roi.y, roi.size, roi.size, 0, 0, 180, 180);
      frames.push(sampleCanvas.toDataURL("image/jpeg", 0.92));
      await new Promise((r) => setTimeout(r, 35));
    }

    const analysis = analyzeRoiFrame();
    const res = await fetch("/api/extract_face", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frames, require_cube_grid: isAuto }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Extraction failed");

    // Backend confirmed no cube grid present (e.g. user's face or empty wall)
    if (data.cube_detected === false) {
      statusBanner.textContent = data.reject_reason || "Hold a cube face inside the 3x3 grid...";
      return;
    }

    // Hard duplicate-color guard: never count the same center color twice!
    const alreadyScannedColors = new Set(state.capturedFaces.map((f) => f.tentative_color));
    if (state.rescanTargetIdx === null && alreadyScannedColors.has(data.tentative_color)) {
      statusBanner.textContent = `Already scanned ${data.tentative_color}! Turn to an unscanned side (${state.capturedFaces.length}/6).`;
      return;
    }

    flashOverlay.classList.add("active");
    setTimeout(() => flashOverlay.classList.remove("active"), 220);
    playChime(740, 0.11);

    if (data.warning) {
      showDiagnostic(data.warning);
    }

    const entry = {
      rgb_medians: data.rgb_medians,
      center_rgb: data.center_rgb,
      tentative_color: data.tentative_color,
      sig: analysis ? analysis.sig : data.rgb_medians,
    };

    if (state.rescanTargetIdx !== null) {
      state.capturedFaces[state.rescanTargetIdx] = entry;
      state.rescanTargetIdx = null;
      state.rescanTargetColor = null;
      updateFacePills();
      await runSolveRequest();
    } else {
      state.capturedFaces.push(entry);
      updateFacePills();
      if (state.capturedFaces.length === 6) {
        statusBanner.textContent = "All 6 sides scanned! Solving cube...";
        await runSolveRequest();
      } else {
        statusBanner.textContent = `Captured ${data.tentative_color}! Turn to another unscanned side (${state.capturedFaces.length}/6).`;
      }
    }
  } catch (err) {
    statusBanner.textContent = `Capture error: ${err.message}`;
  } finally {
    state.steadyFrames = 0;
    state.cooldownUntil = performance.now() + 1000;
    state.capturingBurst = false;
  }
}

async function runSolveRequest() {
  hideDiagnostic();
  unsolvableBanner.classList.add("hidden");
  solveMeta.textContent = "Solving...";

  try {
    const res = await fetch("/api/solve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        faces_rgb: state.capturedFaces.map((f) => f.rgb_medians),
        retry_counts: state.retryCounts,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Solve failed");

    if (data.status === "rescan_needed") {
      const target = data.target_face;
      state.retryCounts[target] = (state.retryCounts[target] || 0) + 1;
      state.rescanTargetIdx = data.target_captured_index;
      state.rescanTargetColor = data.target_color;
      updateFacePills();
      showDiagnostic(`Active Rescan (${state.retryCounts[target]}/2): ${data.reason}`);
      statusBanner.textContent = `Hold the ${data.target_color} face steady in the grid to rescan...`;
      solveMeta.textContent = "Rescan needed";
      playChime(420, 0.16);
      return;
    }

    if (data.status === "aborted" || data.status === "unsolvable") {
      showDiagnostic(data.reason || data.message || "Could not recover valid cube state.");
      solveMeta.textContent = "Needs rescan";
      return;
    }

    if (data.status === "unsolvable_partial") {
      unsolvableBanner.innerHTML = `<strong>Unsolvable Cube Detected:</strong> ${data.message}<br/><strong>Final Step:</strong> ${data.fix_instruction || ""}`;
      unsolvableBanner.classList.remove("hidden");
      solveMeta.textContent = `Partial Solve (${data.move_count} moves)`;
      solveMeta.className = "badge";
    } else {
      solveMeta.textContent = `Verified (${data.move_count} moves • margin ${data.confidence_margin})`;
      solveMeta.className = "badge badge-success";
    }

    playChime(880, 0.18);
    loadSolutionInto3D(data.moves, data.step_states);
    statusBanner.textContent = "Done! Follow the 3D step-by-step instructions on the right.";
  } catch (err) {
    showDiagnostic(`Solver error: ${err.message}`);
    solveMeta.textContent = "Error";
  }
}

function updateFacePills() {
  scanCounter.textContent = `${state.capturedFaces.length} / 6 Scanned`;
  btnUndo.disabled = state.capturedFaces.length === 0;

  const seenColors = new Set(state.capturedFaces.map((f) => f.tentative_color));
  document.querySelectorAll(".face-pill").forEach((el) => {
    const col = el.dataset.color;
    el.classList.remove("done", "rescan");
    if (state.rescanTargetColor === col) {
      el.classList.add("rescan");
    } else if (seenColors.has(col)) {
      el.classList.add("done");
    }
  });
}

function showDiagnostic(msg) {
  diagnosticBox.textContent = msg;
  diagnosticBox.classList.remove("hidden");
}

function hideDiagnostic() {
  diagnosticBox.classList.add("hidden");
}

// ============================================================================
// 4. 3D Solution Playback Controller
// ============================================================================
function loadSolutionInto3D(moves, stepStates) {
  state.moves = moves || [];
  state.stepStates = stepStates || [SOLVED_FACELETS];
  state.currentStep = 0;
  state.playing = false;
  btnPlay.textContent = "▶ Play";

  cube3D.applyFacelets(state.stepStates[0]);
  renderTimeline();
  updateStepUI();
}

function renderTimeline() {
  moveTimeline.innerHTML = "";
  state.moves.forEach((m, i) => {
    const chip = document.createElement("button");
    chip.className = "move-chip";
    chip.textContent = m.notation;
    chip.title = m.description;
    chip.addEventListener("click", () => {
      state.playing = false;
      btnPlay.textContent = "▶ Play";
      state.currentStep = i;
      cube3D.applyFacelets(state.stepStates[i]);
      updateStepUI();
    });
    moveTimeline.appendChild(chip);
  });
}

function updateStepUI() {
  const total = state.moves.length;
  const idx = state.currentStep;

  btnPrev.disabled = idx <= 0 || total === 0;
  btnNext.disabled = idx >= total || total === 0;
  btnReplay.disabled = total === 0 || idx >= total;
  btnPlay.disabled = total === 0;

  const chips = moveTimeline.querySelectorAll(".move-chip");
  chips.forEach((ch, i) => {
    ch.classList.toggle("done", i < idx);
    ch.classList.toggle("active", i === idx);
  });

  if (total === 0) {
    stepLabel.textContent = "Solved!";
    moveBadge.classList.add("hidden");
    stepDescription.textContent = "Your cube is already solved!";
  } else if (idx >= total) {
    stepLabel.textContent = `Complete (${total} / ${total})`;
    moveBadge.textContent = "✓";
    moveBadge.classList.remove("hidden");
    stepDescription.textContent = "Cube solved! Click Prev or any move chip to review.";
  } else {
    const mv = state.moves[idx];
    stepLabel.textContent = `Step ${idx + 1} of ${total}`;
    moveBadge.textContent = mv.notation;
    moveBadge.classList.remove("hidden");
    stepDescription.textContent = mv.description;
  }
}

async function stepForward() {
  if (state.currentStep >= state.moves.length || cube3D.animating) return;
  const idx = state.currentStep;
  const mv = state.moves[idx];
  const nextState = state.stepStates[idx + 1];
  updateStepUI();
  await cube3D.animateMove(mv.notation, parseFloat(speedSlider.value), nextState);
  state.currentStep = idx + 1;
  updateStepUI();
}

async function replayCurrentStep() {
  if (state.currentStep >= state.moves.length || cube3D.animating) return;
  const idx = state.currentStep;
  const mv = state.moves[idx];
  cube3D.applyFacelets(state.stepStates[idx]);
  await cube3D.animateMove(mv.notation, parseFloat(speedSlider.value), state.stepStates[idx + 1]);
  await new Promise((r) => setTimeout(r, 500));
  cube3D.applyFacelets(state.stepStates[idx]);
}

async function togglePlay() {
  if (state.playing) {
    state.playing = false;
    btnPlay.textContent = "▶ Play";
    return;
  }
  if (state.currentStep >= state.moves.length) {
    state.currentStep = 0;
    cube3D.applyFacelets(state.stepStates[0]);
    updateStepUI();
  }
  state.playing = true;
  btnPlay.textContent = "⏸ Pause";
  while (state.playing && state.currentStep < state.moves.length) {
    await stepForward();
    if (state.playing) await new Promise((r) => setTimeout(r, 380 / parseFloat(speedSlider.value)));
  }
  state.playing = false;
  btnPlay.textContent = "▶ Play";
}

// ============================================================================
// 5. Event Listeners & Auto-Capture Loop
// ============================================================================
btnManualSnap.addEventListener("click", () => captureBurstAndExtract(false));

btnUndo.addEventListener("click", () => {
  state.capturedFaces.pop();
  state.rescanTargetIdx = null;
  state.rescanTargetColor = null;
  hideDiagnostic();
  updateFacePills();
  statusBanner.textContent = `Undid last face (${state.capturedFaces.length}/6 scanned).`;
});

btnReset.addEventListener("click", () => {
  state.capturedFaces = [];
  state.rescanTargetIdx = null;
  state.rescanTargetColor = null;
  state.retryCounts = {};
  state.steadyFrames = 0;
  state.playing = false;
  btnPlay.textContent = "▶ Play";
  hideDiagnostic();
  unsolvableBanner.classList.add("hidden");
  updateFacePills();
  solveMeta.textContent = "Waiting for scan";
  solveMeta.className = "badge badge-muted";
  cube3D.applyFacelets(SOLVED_FACELETS);
  state.moves = [];
  state.stepStates = [];
  moveTimeline.innerHTML = "";
  stepLabel.textContent = "Ready";
  moveBadge.classList.add("hidden");
  stepDescription.textContent = "Scan all 6 sides of your cube to see animated 3D instructions here.";
  statusBanner.textContent = "Hold any cube face inside the grid and hold steady...";
});

btnPrev.addEventListener("click", () => {
  if (state.currentStep <= 0) return;
  state.playing = false;
  btnPlay.textContent = "▶ Play";
  state.currentStep -= 1;
  cube3D.applyFacelets(state.stepStates[state.currentStep]);
  updateStepUI();
});

btnNext.addEventListener("click", () => {
  state.playing = false;
  btnPlay.textContent = "▶ Play";
  stepForward();
});

btnReplay.addEventListener("click", () => replayCurrentStep());
btnPlay.addEventListener("click", () => togglePlay());

btnDemoCube.addEventListener("click", async () => {
  const palette = [
    [228, 228, 232], // U White
    [210, 35, 35],   // R Red
    [25, 148, 55],   // F Green
    [220, 205, 38],  // D Yellow
    [240, 108, 18],  // L Orange
    [20, 78, 192],   // B Blue
  ];
  // Verified 8-move scramble: R U R' U' F2 D' L B
  const sampleFacelets = "URBBUFRDDLRDLRDBBLUFFUFFRRRFDDUDDDFFLLBULLRBULBBLBRUUF";
  const faceMap = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };
  const facesRgb = [];
  for (let f = 0; f < 6; f++) {
    const face = [];
    for (let i = 0; i < 9; i++) {
      face.push(palette[faceMap[sampleFacelets[f * 9 + i]]]);
    }
    facesRgb.push(face);
  }
  state.capturedFaces = facesRgb.map((rgb, i) => ({
    rgb_medians: rgb,
    center_rgb: rgb[4],
    tentative_color: ["White", "Red", "Green", "Yellow", "Orange", "Blue"][i],
    sig: rgb,
  }));
  updateFacePills();
  await runSolveRequest();
});

// Auto-capture loop (~12.5 Hz)
setInterval(() => {
  const now = performance.now();
  const canAuto =
    autoToggle.checked &&
    !state.capturingBurst &&
    now >= state.cooldownUntil &&
    (state.capturedFaces.length < 6 || state.rescanTargetIdx !== null);

  const analysis = analyzeRoiFrame();
  if (!canAuto || !analysis) {
    drawOverlay(0, false);
    return;
  }

  // Only start filling the stability progress bar when an actual 3x3 cube grid is detected!
  if (!analysis.hasCubeGrid) {
    state.steadyFrames = 0;
    state.prevSig = null;
    drawOverlay(0, false);
    return;
  }

  if (
    state.prevSig &&
    sigDistance(analysis.sig, state.prevSig) < 7.5 &&
    !looksLikeDuplicateFace(analysis.sig)
  ) {
    state.steadyFrames += 1;
  } else {
    state.steadyFrames = 0;
  }
  state.prevSig = analysis.sig;

  const progress = state.steadyFrames / state.requiredSteadyFrames;
  drawOverlay(progress, true);

  if (state.steadyFrames >= state.requiredSteadyFrames) {
    captureBurstAndExtract(true);
  }
}, 80);

// Initialize health check & webcam
async function init() {
  try {
    const r = await fetch("/api/health");
    const data = await r.json();
    modelBadge.textContent = `Backend ready • ${data.model}`;
  } catch {
    modelBadge.textContent = "Backend unreachable";
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
  } catch (err) {
    statusBanner.textContent = `Webcam access needed (or click "Load Demo Cube"): ${err.message}`;
  }
}

init();
