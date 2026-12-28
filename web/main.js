import loadMujoco from "https://esm.sh/mujoco-js@0.0.7";
import * as THREE from "https://esm.sh/three@0.170.0";
import { OrbitControls } from "https://esm.sh/three@0.170.0/examples/jsm/controls/OrbitControls.js";
import { Controller, quatRotateInverse } from "./controller.js";

const INIT_Z = 0.7569974838291714;
const GRAVITY = 9.81;
const statusEl = document.getElementById("status");

const cmd = [0.6, 0.0, 0.0]; // [vx, vy, wz]
let slopeDeg = 0;
let payloadKg = 0;
let roughAmp = 0;
let roughAmpTarget = 0;
let gravWorldUnit = [0, 0, -1];
let pendingPush = null;
let pushArrowUntil = 0;
let lastPushAt = 0;
const pushArrowDir = new THREE.Vector3(0, 1, 0);

async function fetchPolicyBytes() {
  for (const url of ["./policy.onnx", "../pretrained/g1_walk_v102/policy.onnx"]) {
    const res = await fetch(url);
    if (res.ok) return new Uint8Array(await res.arrayBuffer());
  }
  throw new Error("Could not load policy.onnx");
}

async function mountAssets(mujoco) {
  mujoco.FS.mkdir("/working");
  mujoco.FS.mkdir("/working/assets");

  const [sceneXml, g1Xml] = await Promise.all([
    fetch("./assets/scene_rough.xml").then((r) => r.ok ? r.text() : fetch("./assets/scene.xml").then((r2) => r2.text())),
    fetch("./assets/g1.xml").then((r) => r.text()),
  ]);
  mujoco.FS.writeFile("/working/scene.xml", sceneXml);
  mujoco.FS.writeFile("/working/g1.xml", g1Xml);

  const stls = [...new Set([...g1Xml.matchAll(/file="([^"]+\.STL)"/g)].map((m) => m[1]))];
  let loaded = 0;
  await Promise.all(
    stls.map(async (name) => {
      const buf = new Uint8Array(await (await fetch(`./assets/assets/${name}`)).arrayBuffer());
      mujoco.FS.writeFile(`/working/assets/${name}`, buf);
      statusEl.textContent = `Loading meshes (${++loaded}/${stls.length})…`;
    })
  );
}

function makeGroundTexture(renderer) {
  const size = 256;
  const half = size / 2;
  const c = document.createElement("canvas");
  c.width = c.height = size;
  const ctx = c.getContext("2d");

  // Exact MuJoCo scene.xml groundplane colors: rgb1=(0.2,0.3,0.4), rgb2=(0.1,0.2,0.3)
  ctx.fillStyle = "rgb(51, 77, 102)";
  ctx.fillRect(0, 0, size, size);
  ctx.fillStyle = "rgb(26, 51, 77)";
  ctx.fillRect(half, 0, half, half);
  ctx.fillRect(0, half, half, half);

  // Thin edge mark (mark="edge", markrgb="0.8 0.8 0.8")
  ctx.strokeStyle = "rgba(204, 204, 204, 0.28)";
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, size - 2, size - 2);
  ctx.beginPath();
  ctx.moveTo(half, 0); ctx.lineTo(half, size);
  ctx.moveTo(0, half); ctx.lineTo(size, half);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(125, 125); // 100m plane / 0.8m per 2x2 checker = 0.4m squares
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makePushArrow() {
  const group = new THREE.Group();
  const mat = new THREE.MeshStandardMaterial({
    color: 0xf23838,
    emissive: 0x4a0b0b,
    roughness: 0.35,
    metalness: 0.1,
  });

  // Built along +Y so quaternion.setFromUnitVectors((0,1,0), dir) aligns cleanly
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.46, 16), mat);
  shaft.position.y = 0.23;
  const head = new THREE.Mesh(new THREE.ConeGeometry(0.075, 0.18, 20), mat);
  head.position.y = 0.55;

  group.add(shaft, head);
  group.visible = false;
  return group;
}

function makePerturbVisuals() {
  const boxGeo = new THREE.BoxGeometry(0.24, 0.24, 0.28);
  const box = new THREE.Group();
  const fill = new THREE.Mesh(
    boxGeo,
    new THREE.MeshBasicMaterial({
      color: 0xf23838,
      transparent: true,
      opacity: 0.16,
      depthWrite: false,
    })
  );
  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(boxGeo),
    new THREE.LineBasicMaterial({ color: 0xf23838 })
  );
  box.add(fill, wire);
  box.visible = false;

  const lineGeo = new THREE.BufferGeometry().setFromPoints([
    new THREE.Vector3(),
    new THREE.Vector3(),
  ]);
  const line = new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0xf23838 }));
  line.visible = false;
  return { perturbBox: box, perturbLine: line };
}

function buildScene(model) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  document.body.appendChild(renderer.domElement);

  // Exact MuJoCo scene.xml haze: rgb(0.15, 0.25, 0.35)
  const hazeColor = new THREE.Color(0.15, 0.25, 0.35);
  const scene = new THREE.Scene();
  scene.background = hazeColor;
  scene.fog = new THREE.FogExp2(hazeColor, 0.055);

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.05, 100);
  camera.up.set(0, 0, 1);
  camera.position.set(2.4, -2.2, 1.35);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, 0, 0.75);

  // MuJoCo-style neutral studio lighting + crisp floor shadow
  scene.add(new THREE.HemisphereLight(0xd8e8f8, 0x243b53, 0.85));
  const dir = new THREE.DirectionalLight(0xffffff, 1.8);
  dir.position.set(3, -3, 6);
  dir.castShadow = true;
  dir.shadow.mapSize.set(2048, 2048);
  dir.shadow.camera.near = 0.5;
  dir.shadow.camera.far = 20;
  const s = 3.0;
  dir.shadow.camera.left = -s; dir.shadow.camera.right = s;
  dir.shadow.camera.top = s; dir.shadow.camera.bottom = -s;
  dir.shadow.bias = -0.0005;
  scene.add(dir);
  scene.add(dir.target);

  // World group rotates around Y by slopeDeg so the ground visibly tilts
  // while gravity remains visually straight down on screen.
  const worldGroup = new THREE.Group();
  scene.add(worldGroup);

  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(100, 100),
    new THREE.MeshStandardMaterial({
      map: makeGroundTexture(renderer),
      roughness: 0.38,
      metalness: 0.15,
    })
  );
  floor.receiveShadow = true;
  worldGroup.add(floor);

  let floorRough = null;
  let floorRoughGeo = null;
  if (model.nhfield > 0) {
    const tilePeriod = 8.0;
    const tileCells = 80; // 0.10 m cell spacing matching physics hfield
    floorRoughGeo = new THREE.PlaneGeometry(tilePeriod, tilePeriod, tileCells, tileCells);
    const tex = makeGroundTexture(renderer);
    tex.repeat.set(Math.round(tilePeriod / 0.8), Math.round(tilePeriod / 0.8));
    tex.offset.set(0.5, 0.5); // match floor's 125x125 checker phase at origin
    const roughMat = new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.38,
      metalness: 0.15,
      flatShading: true,
    });
    floorRough = new THREE.Group();
    for (let ky = -4; ky <= 4; ky++) {
      for (let kx = -4; kx <= 4; kx++) {
        const tile = new THREE.Mesh(floorRoughGeo, roughMat);
        tile.position.set(kx * tilePeriod, ky * tilePeriod, 0);
        tile.receiveShadow = true;
        floorRough.add(tile);
      }
    }
    floorRough.visible = false;
    worldGroup.add(floorRough);
  }

  // Build Three.js meshes using MuJoCo material RGBA (black + metal)
  const geomMeshes = [];
  for (let g = 0; g < model.ngeom; g++) {
    if (model.geom_group[g] === 3 || model.geom_type[g] !== 7) continue;
    const meshId = model.geom_dataid[g];
    const vAdr = model.mesh_vertadr[meshId];
    const vNum = model.mesh_vertnum[meshId];
    const fAdr = model.mesh_faceadr[meshId];
    const fNum = model.mesh_facenum[meshId];

    const verts = new Float32Array(vNum * 3);
    for (let i = 0; i < vNum * 3; i++) verts[i] = model.mesh_vert[vAdr * 3 + i];
    const faces = new Uint32Array(fNum * 3);
    for (let i = 0; i < fNum * 3; i++) faces[i] = model.mesh_face[fAdr * 3 + i];

    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(verts, 3));
    geo.setIndex(new THREE.BufferAttribute(faces, 1));
    geo.computeVertexNormals();

    const matId = model.geom_matid[g];
    const r = matId >= 0 ? model.mat_rgba[matId * 4]     : model.geom_rgba[g * 4];
    const gr = matId >= 0 ? model.mat_rgba[matId * 4 + 1] : model.geom_rgba[g * 4 + 1];
    const b = matId >= 0 ? model.mat_rgba[matId * 4 + 2] : model.geom_rgba[g * 4 + 2];
    const isDark = (r + gr + b) / 3 < 0.35;

    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace),
      metalness: isDark ? 0.18 : 0.45,
      roughness: isDark ? 0.42 : 0.30,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    worldGroup.add(mesh);
    geomMeshes.push({ g, mesh });
  }

  // Visible orange backpack payload box attached to torso_link (matches demo video)
  const payloadMesh = new THREE.Mesh(
    new THREE.BoxGeometry(0.17, 0.28, 0.28),
    new THREE.MeshStandardMaterial({
      color: new THREE.Color().setRGB(0.96, 0.56, 0.08, THREE.SRGBColorSpace),
      roughness: 0.35,
      metalness: 0.15,
    })
  );
  payloadMesh.castShadow = true;
  payloadMesh.receiveShadow = true;
  payloadMesh.visible = false;
  worldGroup.add(payloadMesh);

  // Visual 3D push arrow shown briefly on lateral impulse
  const pushArrow = makePushArrow();
  worldGroup.add(pushArrow);

  // Red perturbation box + spring tether for Ctrl+drag body perturbation
  const { perturbBox, perturbLine } = makePerturbVisuals();
  worldGroup.add(perturbBox, perturbLine);

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  return {
    renderer, scene, worldGroup, camera, controls,
    geomMeshes, floor, floorRough, floorRoughGeo, dir, payloadMesh, pushArrow, perturbBox, perturbLine,
  };
}

async function init() {
  ort.env.wasm.numThreads = 1;
  statusEl.textContent = "Loading MuJoCo WASM & ONNX…";

  const [mujoco, meta, policyBytes] = await Promise.all([
    loadMujoco(),
    fetch("./policy_meta.json").then((r) => r.json()),
    fetchPolicyBytes(),
  ]);

  const [session] = await Promise.all([
    ort.InferenceSession.create(policyBytes, { executionProviders: ["wasm"] }),
    mountAssets(mujoco),
  ]);

  const model = mujoco.MjModel.loadFromXML("/working/scene.xml");
  const data = new mujoco.MjData(model);
  const ctrl = new Controller(session, meta);

  // Cache torso body ID and baseline mass/inertia for real-time payload updates
  const torsoId = mujoco.mj_name2id(model, 1, "torso_link"); // 1 = mjOBJ_BODY
  const baseTorsoMass = torsoId >= 0 ? model.body_mass[torsoId] : 0;
  const baseTorsoInertia = torsoId >= 0
    ? [
        model.body_inertia[torsoId * 3],
        model.body_inertia[torsoId * 3 + 1],
        model.body_inertia[torsoId * 3 + 2],
      ]
    : [0, 0, 0];

  // Map policy joints & apply PD gains
  const qadr = [];
  const vadr = [];
  const byJoint = new Map();
  for (let a = 0; a < model.nu; a++) byJoint.set(model.actuator_trnid[a * 2], a);

  const act = [];
  for (let i = 0; i < meta.joint_names.length; i++) {
    const jid = mujoco.mj_name2id(model, 3, meta.joint_names[i]); // 3 = mjOBJ_JOINT
    qadr.push(model.jnt_qposadr[jid]);
    vadr.push(model.jnt_dofadr[jid]);
    const a = byJoint.get(jid);
    act.push(a);
    model.actuator_gainprm[a * 10] = ctrl.kp[i];
    model.actuator_biasprm[a * 10 + 1] = -ctrl.kp[i];
    model.actuator_biasprm[a * 10 + 2] = -ctrl.kd[i];
  }

  const nSub = Math.max(1, Math.round(ctrl.dt / model.opt.timestep));
  const {
    renderer, scene, worldGroup, camera, controls,
    geomMeshes, floor, floorRough, floorRoughGeo, dir, payloadMesh, pushArrow, perturbBox, perturbLine,
  } = buildScene(model);

  const flatGeomId = mujoco.mj_name2id(model, 5, "floor_flat"); // 5 = mjOBJ_GEOM
  const roughGeomId = mujoco.mj_name2id(model, 5, "floor_rough");
  const hasHfield = model.nhfield > 0 && roughGeomId >= 0 && Boolean(floorRough);
  let roughCentered = null;
  let roughZMax = 0.30;
  let roughZeroNorm = 0.5;
  let roughMinCentered = -0.5;
  let roughNrow = 0;
  let roughNcol = 0;
  let roughHx = 10.0;
  let roughHy = 10.0;
  let roughWrapPeriod = 8.0;

  if (hasHfield) {
    roughNrow = model.hfield_nrow[0];
    roughNcol = model.hfield_ncol[0];
    roughHx = model.hfield_size[0];
    roughHy = model.hfield_size[1];
    roughZMax = model.hfield_size[2] || 0.30;
    const roughZOffset = model.geom_pos[roughGeomId * 3 + 2] || 0;
    roughZeroNorm = Math.max(0, Math.min(1, -roughZOffset / roughZMax));
    const dx = (2 * roughHx) / (roughNcol - 1);
    const dy = (2 * roughHy) / (roughNrow - 1);
    // Periodic 8.0 m tile (exact multiple of 0.10 m grid & 0.8 m checker)
    const px = Math.max(1, Math.round(8.0 / dx));
    const py = Math.max(1, Math.round(8.0 / dy));
    roughWrapPeriod = px * dx;
    const wx = (2 * Math.PI) / (px * dx);
    const wy = (2 * Math.PI) / (py * dy);
    let seed = 1337;
    const rand = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const facetsTile = new Float32Array(py * px);
    for (let i = 0; i < facetsTile.length; i++) facetsTile[i] = rand();

    // Build one canonical periodic 8.0 m tile centered at zero mean, then sample identically
    // into both the 20 m x 20 m MuJoCo hfield and the 72 m x 72 m Three.js visual tile mesh.
    const tileRaw = new Float32Array(py * px);
    let sum = 0;
    for (let tr = 0; tr < py; tr++) {
      const y = tr * dy;
      for (let tc = 0; tc < px; tc++) {
        const x = tc * dx;
        const ridges = 0.5 + 0.5 * Math.sin(2 * wx * x + wy * y) * Math.cos(2 * wy * y - wx * x);
        const facets = facetsTile[tr * px + tc];
        const v = Math.pow(Math.max(0, Math.min(1, 0.45 * ridges + 0.55 * facets)), 1.15);
        tileRaw[tr * px + tc] = v;
        sum += v;
      }
    }
    // 5-point periodic rock-facet pass removes 1-cell Nyquist needle spikes (>50 deg) while keeping full amplitude.
    const tileSmooth = new Float32Array(py * px);
    let tMin = Infinity, tMax = -Infinity;
    for (let tr = 0; tr < py; tr++) {
      const rUp = (tr + py - 1) % py;
      const rDn = (tr + 1) % py;
      for (let tc = 0; tc < px; tc++) {
        const cLt = (tc + px - 1) % px;
        const cRt = (tc + 1) % px;
        const v = (
          tileRaw[tr * px + tc]
          + tileRaw[rUp * px + tc] + tileRaw[rDn * px + tc]
          + tileRaw[tr * px + cLt] + tileRaw[tr * px + cRt]
        ) * 0.2;
        tileSmooth[tr * px + tc] = v;
        if (v < tMin) tMin = v;
        if (v > tMax) tMax = v;
      }
    }
    const tSpan = Math.max(tMax - tMin, 1e-6);
    let sumSm = 0;
    for (let i = 0; i < tileSmooth.length; i++) {
      tileSmooth[i] = (tileSmooth[i] - tMin) / tSpan;
      sumSm += tileSmooth[i];
    }
    const mean = sumSm / tileSmooth.length;
    const tileCentered = new Float32Array(tileSmooth.length);
    roughMinCentered = 0;
    for (let i = 0; i < tileSmooth.length; i++) {
      const v = tileSmooth[i] - mean;
      tileCentered[i] = v;
      if (v < roughMinCentered) roughMinCentered = v;
    }

    const halfCol = Math.round(roughHx / dx);
    const halfRow = Math.round(roughHy / dy);
    roughCentered = new Float32Array(roughNrow * roughNcol);
    for (let r = 0; r < roughNrow; r++) {
      const tr = (((r - halfRow) % py) + py) % py;
      for (let c = 0; c < roughNcol; c++) {
        const tc = (((c - halfCol) % px) + px) % px;
        roughCentered[r * roughNcol + c] = tileCentered[tr * px + tc];
      }
    }

    const posAttr = floorRoughGeo.attributes.position;
    const tileHalfC = Math.round(px / 2);
    const tileHalfR = Math.round(py / 2);
    for (let r = 0; r <= py; r++) {
      const meshRow = py - r;
      const tr = (((r - tileHalfR) % py) + py) % py;
      for (let c = 0; c <= px; c++) {
        const tc = (((c - tileHalfC) % px) + px) % px;
        posAttr.setZ(meshRow * (px + 1) + c, tileCentered[tr * px + tc]);
      }
    }
    posAttr.needsUpdate = true;
    floorRoughGeo.computeVertexNormals();
  }

  function sampleRoughCentered(x, y) {
    if (!roughCentered) return 0;
    const u = ((x + roughHx) / (2 * roughHx)) * (roughNcol - 1);
    const v = ((y + roughHy) / (2 * roughHy)) * (roughNrow - 1);
    const c0 = Math.max(0, Math.min(roughNcol - 2, Math.floor(u)));
    const r0 = Math.max(0, Math.min(roughNrow - 2, Math.floor(v)));
    const fc = Math.max(0, Math.min(1, u - c0));
    const fr = Math.max(0, Math.min(1, v - r0));
    const i00 = r0 * roughNcol + c0;
    const h0 = roughCentered[i00] * (1 - fc) + roughCentered[i00 + 1] * fc;
    const h1 = roughCentered[i00 + roughNcol] * (1 - fc) + roughCentered[i00 + roughNcol + 1] * fc;
    return h0 * (1 - fr) + h1 * fr;
  }

  function sampleGroundZ(x, y, amp = roughAmp) {
    return (hasHfield && amp > 1e-4) ? sampleRoughCentered(x, y) * amp : 0;
  }

  let scanGrid = null;
  let scanBuf = null;
  if (ctrl.scanSize > 0 && ctrl.scanX && ctrl.scanY) {
    scanGrid = [];
    for (let ix = 0; ix < ctrl.scanX.length; ix++) {
      for (let iy = 0; iy < ctrl.scanY.length; iy++) {
        scanGrid.push([ctrl.scanX[ix], ctrl.scanY[iy]]);
      }
    }
    scanBuf = new Float32Array(ctrl.scanSize);
  }

  function computeHeightScan(q) {
    if (!scanGrid || !scanBuf) return null;
    const [w, x, y, z] = q;
    const yaw = Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const bx = data.qpos[0], by = data.qpos[1], bz = data.qpos[2];
    for (let i = 0; i < scanGrid.length; i++) {
      const [gx, gy] = scanGrid[i];
      const wx = bx + c * gx - s * gy;
      const wy = by + s * gx + c * gy;
      const gz = sampleGroundZ(wx, wy);
      const val = bz - gz - ctrl.baseHeightTarget;
      scanBuf[i] = val < -1 ? -1 : val > 1 ? 1 : val;
    }
    return scanBuf;
  }

  function applyRoughAmp(amp, trackRobot = false) {
    const prevAmp = roughAmp;
    roughAmp = hasHfield ? Math.max(0, Math.min(0.20, amp)) : 0;
    const active = hasHfield && roughAmp > 1e-4;
    if (flatGeomId >= 0) {
      model.geom_contype[flatGeomId] = active ? 0 : 1;
      model.geom_conaffinity[flatGeomId] = active ? 0 : 1;
    }
    if (roughGeomId >= 0) {
      model.geom_contype[roughGeomId] = active ? 1 : 0;
      model.geom_conaffinity[roughGeomId] = active ? 1 : 0;
    }
    if (active && roughCentered) {
      // Scale hfield_data around roughZeroNorm (z=0) while keeping XML hfield_size[2] immutable.
      const scale = roughAmp / roughZMax;
      const hf = model.hfield_data;
      for (let i = 0; i < roughCentered.length; i++) {
        const h = roughZeroNorm + roughCentered[i] * scale;
        hf[i] = h < 0 ? 0 : h > 1 ? 1 : h;
      }
      floorRough.scale.z = roughAmp;
    }
    if (trackRobot && hasHfield && Math.abs(roughAmp - prevAmp) > 1e-7) {
      // Keep the robot's height above the local terrain continuous so rising facets never impale planted feet.
      const px = data.qpos[0], py = data.qpos[1];
      const dz = sampleGroundZ(px, py, roughAmp) - sampleGroundZ(px, py, prevAmp);
      if (Math.abs(dz) > 1e-6) data.qpos[2] += dz;
    }
    floor.visible = !active;
    floor.position.z = 0;
    if (floorRough) floorRough.visible = active;
  }

  function setRoughAmp(amp, immediate = false) {
    roughAmpTarget = hasHfield ? Math.max(0, Math.min(0.20, amp)) : 0;
    if (immediate) applyRoughAmp(roughAmpTarget, false);
  }

  function applySlope(deg) {
    slopeDeg = Math.max(-9, Math.min(9, deg));
    const rad = THREE.MathUtils.degToRad(slopeDeg);
    const gx = Math.sin(rad);
    const gz = -Math.cos(rad);
    model.opt.gravity[0] = GRAVITY * gx;
    model.opt.gravity[1] = 0;
    model.opt.gravity[2] = GRAVITY * gz;
    gravWorldUnit = [gx, 0, gz];
  }

  function applyPayload(kg) {
    payloadKg = Math.max(0, Math.min(12, kg));
    if (torsoId >= 0 && baseTorsoMass > 0) {
      const m1 = baseTorsoMass + payloadKg;
      const scale = m1 / baseTorsoMass;
      model.body_mass[torsoId] = m1;
      model.body_inertia[torsoId * 3]     = baseTorsoInertia[0] * scale;
      model.body_inertia[torsoId * 3 + 1] = baseTorsoInertia[1] * scale;
      model.body_inertia[torsoId * 3 + 2] = baseTorsoInertia[2] * scale;
    }
    payloadMesh.visible = payloadKg > 0;
    const s = 0.65 + 0.35 * (payloadKg / 12);
    payloadMesh.scale.set(s, 1, s);
  }

  function applyDirectionalPush(dirX, dirY, dirZ = 0) {
    const now = performance.now();
    if (now - lastPushAt < 400) return; // let the robot start recovering before stacking hits
    const len = Math.hypot(dirX, dirY, dirZ);
    if (len < 1e-6) return;
    const nx = dirX / len;
    const ny = dirY / len;
    const nz = dirZ / len;
    // Match local viewer: survivable horizontal + crisp vertical impulse
    const hard = slopeDeg !== 0 || payloadKg > 0 || cmd[0] > 0.8;
    const mag = hard ? 0.60 : 0.75;
    const magZ = hard ? 0.45 : 0.55;
    const vz = Math.max(-magZ, Math.min(magZ, nz * magZ));
    pendingPush = [nx * mag, ny * mag, vz];
    pushArrowDir.set(nx, ny, nz);
    lastPushAt = now;
    pushArrowUntil = now + 650;
  }

  function triggerPush() {
    const theta = Math.random() * Math.PI * 2;
    const dirZ = (Math.random() - 0.5) * 0.3;
    applyDirectionalPush(Math.cos(theta), Math.sin(theta), dirZ);
  }

  const pert = {
    active: false,
    mode: "translate", // "translate" | "rotate"
    bodyId: -1,
    refPos: new THREE.Vector3(),
    refQuat: new THREE.Quaternion(),
    prevX: 0,
    prevY: 0,
  };

  function stopPerturb() {
    if (!pert.active) return;
    pert.active = false;
    pert.bodyId = -1;
    data.xfrc_applied.fill(0);
    perturbBox.visible = false;
    perturbLine.visible = false;
    controls.enabled = true;
  }

  function resetSim() {
    stopPerturb();
    mujoco.mj_resetData(model, data);
    data.qpos[2] = INIT_Z;
    data.qpos[3] = 1; data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = 0;
    for (let i = 0; i < act.length; i++) {
      data.qpos[qadr[i]] = ctrl.home[i];
      data.ctrl[act[i]] = ctrl.home[i];
    }
    applySlope(slopeDeg);
    applyPayload(payloadKg);
    setRoughAmp(roughAmpTarget, true);
    if (roughAmp > 1e-4) data.qpos[2] = INIT_Z + sampleGroundZ(0, 0, roughAmp) + 0.02;
    mujoco.mj_forward(model, data);
    ctrl.reset();
    pushArrowUntil = 0;
    pushArrow.visible = false;
    controls.target.set(0, 0, 0.75);
    camera.position.set(2.4, -2.2, 1.35);
  }
  setRoughAmp(0, true);
  resetSim();

  // Wire UI sliders, presets & buttons
  const presetBtns = {
    push: document.getElementById("preset-push"),
    slope: document.getElementById("preset-slope"),
    payload: document.getElementById("preset-payload"),
    sprint: document.getElementById("preset-sprint"),
  };

  function updatePresetHighlights() {
    presetBtns.slope.classList.toggle("active", Math.abs(slopeDeg) >= 9 && payloadKg === 0);
    presetBtns.payload.classList.toggle("active", payloadKg >= 12 && slopeDeg === 0);
    presetBtns.sprint.classList.toggle("active", cmd[0] >= 0.95 && Math.abs(cmd[2]) >= 0.2 && slopeDeg === 0 && payloadKg === 0);
    presetBtns.push.classList.toggle("active", slopeDeg === 0 && payloadKg === 0 && Math.abs(cmd[0] - 0.6) < 0.06 && Math.abs(cmd[2]) < 0.05);
  }

  const syncUI = () => {
    document.getElementById("vx").value = cmd[0];
    document.getElementById("vy").value = cmd[1];
    document.getElementById("wz").value = cmd[2];
    document.getElementById("slope").value = slopeDeg;
    document.getElementById("payload").value = payloadKg;
    const roughEl = document.getElementById("rough");
    if (roughEl) roughEl.value = roughAmpTarget.toFixed(2);

    document.getElementById("vx-val").textContent = cmd[0].toFixed(2);
    document.getElementById("vy-val").textContent = cmd[1].toFixed(2);
    document.getElementById("wz-val").textContent = cmd[2].toFixed(2);
    const roundedSlope = Math.round(slopeDeg);
    document.getElementById("slope-val").textContent = roundedSlope > 0 ? `+${roundedSlope}` : String(roundedSlope);
    document.getElementById("payload-val").textContent = String(Math.round(payloadKg));
    const roughValEl = document.getElementById("rough-val");
    if (roughValEl) roughValEl.textContent = roughAmpTarget.toFixed(2);
    updatePresetHighlights();
  };

  for (const [id, idx] of [["vx", 0], ["vy", 1], ["wz", 2]]) {
    document.getElementById(id).addEventListener("input", (e) => {
      cmd[idx] = parseFloat(e.target.value);
      syncUI();
    });
  }
  document.getElementById("slope").addEventListener("input", (e) => {
    applySlope(parseFloat(e.target.value));
    syncUI();
  });
  document.getElementById("payload").addEventListener("input", (e) => {
    applyPayload(parseFloat(e.target.value));
    syncUI();
  });

  // Four 1-click presets matching the 4 segments of g1_robust_demo.mp4
  presetBtns.push.onclick = () => {
    cmd[0] = 0.6; cmd[1] = 0.0; cmd[2] = 0.0;
    applySlope(0);
    applyPayload(0);
    syncUI();
    triggerPush();
  };
  presetBtns.slope.onclick = () => {
    cmd[0] = 0.6; cmd[1] = 0.0; cmd[2] = 0.0;
    applySlope(slopeDeg >= 9 ? 0 : 9);
    applyPayload(0);
    syncUI();
  };
  presetBtns.payload.onclick = () => {
    cmd[0] = 0.6; cmd[1] = 0.0; cmd[2] = 0.0;
    applySlope(0);
    applyPayload(payloadKg >= 12 ? 0 : 12);
    syncUI();
  };
  presetBtns.sprint.onclick = () => {
    cmd[0] = 1.0; cmd[1] = 0.0; cmd[2] = 0.4;
    applySlope(0);
    applyPayload(0);
    syncUI();
  };

  // Left-click anywhere on the 3D viewport to push the torso from that 3D point
  const raycaster = new THREE.Raycaster();
  const pointerNdc = new THREE.Vector2();
  const pushPlane = new THREE.Plane();
  const planeNormal = new THREE.Vector3();
  const torsoLocal = new THREE.Vector3();
  const torsoWorld = new THREE.Vector3();
  const hitWorld = new THREE.Vector3();
  const hitLocal = new THREE.Vector3();
  const invWorldQuat = new THREE.Quaternion();
  const geomMeshList = geomMeshes.map(({ mesh }) => mesh);
  const meshToBody = new Map(geomMeshes.map(({ g, mesh }) => [mesh, model.geom_bodyid[g]]));
  const pertMat4 = new THREE.Matrix4();
  const bodyQuatTmp = new THREE.Quaternion();
  const qErrTmp = new THREE.Quaternion();
  const qRotX = new THREE.Quaternion();
  const qRotY = new THREE.Quaternion();
  const camRight = new THREE.Vector3();
  const camUp = new THREE.Vector3();
  const camFwd = new THREE.Vector3();
  let clickDown = null;

  function bodyQuatFromData(bid, out) {
    const o = bid * 9;
    const R = data.xmat;
    pertMat4.set(R[o], R[o+1], R[o+2], 0, R[o+3], R[o+4], R[o+5], 0, R[o+6], R[o+7], R[o+8], 0, 0, 0, 0, 1);
    return out.setFromRotationMatrix(pertMat4);
  }

  renderer.domElement.addEventListener("contextmenu", (e) => {
    if (pert.active || e.ctrlKey) e.preventDefault();
  });

  renderer.domElement.addEventListener("pointerdown", (e) => {
    if (e.button === 0 && e.ctrlKey) {
      e.preventDefault();
      e.stopPropagation();
      clickDown = null;

      const rect = renderer.domElement.getBoundingClientRect();
      pointerNdc.set(
        ((e.clientX - rect.left) / rect.width) * 2 - 1,
        -((e.clientY - rect.top) / rect.height) * 2 + 1
      );
      raycaster.setFromCamera(pointerNdc, camera);
      const hits = raycaster.intersectObjects(geomMeshList, false);
      let bid = -1;
      for (const h of hits) {
        const candidate = meshToBody.get(h.object) ?? -1;
        if (candidate > 0) { bid = candidate; break; }
      }
      if (bid <= 0) bid = torsoId;
      if (bid <= 0) return;

      pert.active = true;
      pert.mode = e.shiftKey ? "rotate" : "translate";
      pert.bodyId = bid;
      pert.refPos.set(data.xpos[bid * 3], data.xpos[bid * 3 + 1], data.xpos[bid * 3 + 2]);
      bodyQuatFromData(bid, pert.refQuat);
      pert.prevX = e.clientX;
      pert.prevY = e.clientY;
      controls.enabled = false;
      return;
    }
    if (e.button === 0) clickDown = { x: e.clientX, y: e.clientY };
  }, { capture: true });

  window.addEventListener("pointermove", (e) => {
    if (!pert.active) return;
    const dx = e.clientX - pert.prevX;
    const dy = e.clientY - pert.prevY;
    pert.prevX = e.clientX;
    pert.prevY = e.clientY;
    const scale = Math.max(1, window.innerHeight);

    camera.getWorldDirection(camFwd);
    camRight.crossVectors(camFwd, camera.up).normalize();
    camUp.crossVectors(camRight, camFwd).normalize();
    invWorldQuat.copy(worldGroup.quaternion).invert();
    camRight.applyQuaternion(invWorldQuat).normalize();
    camUp.applyQuaternion(invWorldQuat).normalize();

    if (pert.mode === "translate") {
      const dist = camera.position.distanceTo(controls.target);
      const step = dist * 0.28 / scale;
      pert.refPos.addScaledVector(camRight, dx * step);
      pert.refPos.addScaledVector(camUp, -dy * step);
    } else {
      const angleScale = 2.2 / scale;
      qRotY.setFromAxisAngle(camUp, dx * angleScale);
      qRotX.setFromAxisAngle(camRight, dy * angleScale);
      pert.refQuat.premultiply(qRotY).premultiply(qRotX).normalize();
    }
  });

  window.addEventListener("pointerup", () => { if (pert.active) stopPerturb(); });
  window.addEventListener("pointercancel", () => { if (pert.active) stopPerturb(); });
  window.addEventListener("blur", () => { if (pert.active) stopPerturb(); });

  renderer.domElement.addEventListener("pointerup", (e) => {
    if (pert.active) { stopPerturb(); return; }
    if (e.button !== 0 || !clickDown) return;
    const moved = Math.hypot(e.clientX - clickDown.x, e.clientY - clickDown.y);
    clickDown = null;
    if (moved > 6 || torsoId < 0) return; // ignore camera orbit drags

    const rect = renderer.domElement.getBoundingClientRect();
    pointerNdc.set(
      ((e.clientX - rect.left) / rect.width) * 2 - 1,
      -((e.clientY - rect.top) / rect.height) * 2 + 1
    );
    raycaster.setFromCamera(pointerNdc, camera);

    worldGroup.updateMatrixWorld();
    torsoLocal.set(data.xpos[torsoId * 3], data.xpos[torsoId * 3 + 1], data.xpos[torsoId * 3 + 2]);
    torsoWorld.copy(torsoLocal).applyMatrix4(worldGroup.matrixWorld);

    // Intersect click ray with the camera-facing plane through the torso for full 3D angles
    camera.getWorldDirection(planeNormal);
    pushPlane.setFromNormalAndCoplanarPoint(planeNormal, torsoWorld);

    let dx = 0;
    let dy = 0;
    let dz = 0;
    if (raycaster.ray.intersectPlane(pushPlane, hitWorld)) {
      hitLocal.copy(hitWorld);
      worldGroup.worldToLocal(hitLocal);
      dx = torsoLocal.x - hitLocal.x;
      dy = torsoLocal.y - hitLocal.y;
      dz = torsoLocal.z - hitLocal.z;
    }

    // Fallback if clicking directly on the torso: push straight away along the 3D click ray
    if (Math.hypot(dx, dy, dz) < 0.08) {
      invWorldQuat.copy(worldGroup.quaternion).invert();
      hitLocal.copy(raycaster.ray.direction).applyQuaternion(invWorldQuat);
      dx = hitLocal.x;
      dy = hitLocal.y;
      dz = hitLocal.z;
    }

    if (Math.hypot(dx, dy, dz) > 1e-4) applyDirectionalPush(dx, dy, dz);
  });

  document.getElementById("btn-push").onclick = triggerPush;
  document.getElementById("btn-stop").onclick = () => { cmd[0] = cmd[1] = cmd[2] = 0; syncUI(); };
  document.getElementById("btn-reset").onclick = resetSim;
  const roughInput = document.getElementById("rough");
  if (roughInput) {
    roughInput.addEventListener("input", (e) => {
      setRoughAmp(parseFloat(e.target.value));
      syncUI();
    });
  }

  const hudEl = document.getElementById("hud");

  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key;
    if (k === "ArrowUp" || k === "w" || k === "W") cmd[0] = Math.round(Math.min(1.0, cmd[0] + 0.1) * 100) / 100;
    else if (k === "ArrowDown" || k === "s" || k === "S") cmd[0] = Math.round(Math.max(-0.5, cmd[0] - 0.1) * 100) / 100;
    else if (k === "ArrowLeft" || k === "a" || k === "A") cmd[2] = Math.round(Math.min(1.0, cmd[2] + 0.15) * 100) / 100;
    else if (k === "ArrowRight" || k === "d" || k === "D") cmd[2] = Math.round(Math.max(-1.0, cmd[2] - 0.15) * 100) / 100;
    else if (k === "q" || k === "Q" || k === ",") cmd[1] = Math.round(Math.min(0.5, cmd[1] + 0.1) * 100) / 100;
    else if (k === "e" || k === "E" || k === ".") cmd[1] = Math.round(Math.max(-0.5, cmd[1] - 0.1) * 100) / 100;
    else if (k === " ") { e.preventDefault(); cmd[0] = cmd[1] = cmd[2] = 0; }
    else if (k === "p" || k === "P") triggerPush();
    else if (k === "g" || k === "G") applySlope(slopeDeg === 0 ? 9 : slopeDeg > 0 ? -9 : 0);
    else if (k === "[") applySlope(Math.round(slopeDeg - 1));
    else if (k === "]") applySlope(Math.round(slopeDeg + 1));
    else if (k === "b" || k === "B") applyPayload(payloadKg > 0 ? 0 : 12);
    else if (k === "-") applyPayload(Math.round(payloadKg - 1));
    else if (k === "=" || k === "+") applyPayload(Math.round(payloadKg + 1));
    else if (k === "1") { presetBtns.push.click(); return; }
    else if (k === "2") { presetBtns.slope.click(); return; }
    else if (k === "3") { presetBtns.payload.click(); return; }
    else if (k === "4") { presetBtns.sprint.click(); return; }
    else if (k === "r" || k === "R") resetSim();
    else if (k === "t" || k === "T") { setRoughAmp(roughAmpTarget > 0 ? 0 : 0.09); }
    else if (k === "h" || k === "H" || k === "Tab") { e.preventDefault(); hudEl.hidden = !hudEl.hidden; return; }
    else return;
    syncUI();
  });
  syncUI();
  statusEl.textContent = "Running · 50 Hz ONNX";

  const mat4 = new THREE.Matrix4();
  const payloadOffset = new THREE.Vector3();
  const yAxis = new THREE.Vector3(0, 1, 0);
  const jp = new Float64Array(act.length);
  const jv = new Float64Array(act.length);
  let stepping = false;
  let lastT = performance.now();
  let accum = 0;

  async function animate(now) {
    requestAnimationFrame(animate);
    accum = Math.min(accum + (now - lastT) / 1000, 0.06);
    lastT = now;

    if (!stepping && accum >= ctrl.dt) {
      stepping = true;
      accum -= ctrl.dt;
      const q = [data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6]];
      const gyro = [data.qvel[3], data.qvel[4], data.qvel[5]];
      const grav = quatRotateInverse(q, gravWorldUnit);
      for (let i = 0; i < act.length; i++) {
        jp[i] = data.qpos[qadr[i]];
        jv[i] = data.qvel[vadr[i]];
      }
      const targets = await ctrl.step(gyro, grav, cmd, jp, jv, computeHeightScan(q));
      for (let i = 0; i < act.length; i++) data.ctrl[act[i]] = targets[i];
      if (pendingPush) {
        data.qvel[0] += pendingPush[0];
        data.qvel[1] += pendingPush[1];
        data.qvel[2] += pendingPush[2];
        pendingPush = null;
      }
      data.xfrc_applied.fill(0);
      if (pert.active && pert.bodyId > 0) {
        const bid = pert.bodyId;
        if (pert.mode === "translate") {
          const hard = slopeDeg !== 0 || payloadKg > 0 || cmd[0] > 0.8;
          const maxF = hard ? 16.0 : 24.0;
          let fx = 60.0 * (pert.refPos.x - data.xpos[bid * 3]);
          let fy = 60.0 * (pert.refPos.y - data.xpos[bid * 3 + 1]);
          let fz = Math.max(-8.0, Math.min(8.0, 14.0 * (pert.refPos.z - data.xpos[bid * 3 + 2])));
          const fn = Math.hypot(fx, fy, fz);
          if (fn > maxF) { const s = maxF / fn; fx *= s; fy *= s; fz *= s; }
          data.xfrc_applied[bid * 6] = fx;
          data.xfrc_applied[bid * 6 + 1] = fy;
          data.xfrc_applied[bid * 6 + 2] = fz;
        } else {
          bodyQuatFromData(bid, bodyQuatTmp);
          qErrTmp.copy(pert.refQuat).multiply(bodyQuatTmp.invert());
          if (qErrTmp.w < 0) qErrTmp.set(-qErrTmp.x, -qErrTmp.y, -qErrTmp.z, -qErrTmp.w);
          let tx = 28.0 * 2.0 * qErrTmp.x;
          let ty = 28.0 * 2.0 * qErrTmp.y;
          let tz = 28.0 * 2.0 * qErrTmp.z;
          const tn = Math.hypot(tx, ty, tz);
          if (tn > 11.0) { const s = 11.0 / tn; tx *= s; ty *= s; tz *= s; }
          data.xfrc_applied[bid * 6 + 3] = tx;
          data.xfrc_applied[bid * 6 + 4] = ty;
          data.xfrc_applied[bid * 6 + 5] = tz;
        }
      }
      if (hasHfield && Math.abs(roughAmp - roughAmpTarget) > 1e-6) {
        const maxDelta = 0.75 * ctrl.dt;
        const delta = Math.max(-maxDelta, Math.min(maxDelta, roughAmpTarget - roughAmp));
        applyRoughAmp(roughAmp + delta, true);
      }
      for (let s = 0; s < nSub; s++) mujoco.mj_step(model, data);

      // Keep robot inside +/-4.8 m at all times (flat or rough) so activating the hfield never teleports.
      if (hasHfield) {
        const lim = 4.8;
        let sx = 0, sy = 0;
        while (data.qpos[0] + sx > lim) sx -= roughWrapPeriod;
        while (data.qpos[0] + sx < -lim) sx += roughWrapPeriod;
        while (data.qpos[1] + sy > lim) sy -= roughWrapPeriod;
        while (data.qpos[1] + sy < -lim) sy += roughWrapPeriod;
        if (sx !== 0 || sy !== 0) {
          data.qpos[0] += sx;
          data.qpos[1] += sy;
          controls.target.x += sx;
          controls.target.y += sy;
          camera.position.x += sx;
          camera.position.y += sy;
          if (pert.active) { pert.refPos.x += sx; pert.refPos.y += sy; }
          mujoco.mj_forward(model, data);
        }
      }

      const upZ = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
      if (data.qpos[2] - sampleGroundZ(data.qpos[0], data.qpos[1]) < 0.45 || upZ < 0.4) resetSim();
      stepping = false;
    }

    // Sync visuals, follow pelvis, and snap infinite floor + shadow frustum
    const px = data.qpos[0], py = data.qpos[1];
    const dx = px - controls.target.x, dy = py - controls.target.y;
    controls.target.x = px;
    controls.target.y = py;
    camera.position.x += dx;
    camera.position.y += dy;
    if (pert.active) {
      pert.refPos.x += dx;
      pert.refPos.y += dy;
    }

    // Pivot worldGroup around (px, py, 0) so the floor visibly slopes without camera drift
    const rad = THREE.MathUtils.degToRad(slopeDeg);
    worldGroup.rotation.y = rad;
    worldGroup.position.set(px * (1 - Math.cos(rad)), 0, px * Math.sin(rad));

    floor.position.x = Math.floor(px / 0.8) * 0.8;
    floor.position.y = Math.floor(py / 0.8) * 0.8;
    dir.position.set(px + 3, py - 3, 6);
    dir.target.position.set(px, py, 0);

    for (const { g, mesh } of geomMeshes) {
      mesh.position.set(data.geom_xpos[g * 3], data.geom_xpos[g * 3 + 1], data.geom_xpos[g * 3 + 2]);
      const o = g * 9;
      const R = data.geom_xmat;
      mat4.set(R[o], R[o+1], R[o+2], 0, R[o+3], R[o+4], R[o+5], 0, R[o+6], R[o+7], R[o+8], 0, 0, 0, 0, 1);
      mesh.quaternion.setFromRotationMatrix(mat4);
    }

    // Sync orange backpack payload box to torso_link
    if (torsoId >= 0 && payloadMesh.visible) {
      const o = torsoId * 9;
      const R = data.xmat;
      mat4.set(R[o], R[o+1], R[o+2], 0, R[o+3], R[o+4], R[o+5], 0, R[o+6], R[o+7], R[o+8], 0, 0, 0, 0, 1);
      payloadMesh.quaternion.setFromRotationMatrix(mat4);
      payloadOffset.set(-0.14, 0.0, 0.10).applyQuaternion(payloadMesh.quaternion);
      payloadMesh.position.set(
        data.xpos[torsoId * 3] + payloadOffset.x,
        data.xpos[torsoId * 3 + 1] + payloadOffset.y,
        data.xpos[torsoId * 3 + 2] + payloadOffset.z
      );
    }

    // Sync 3D red push arrow beside torso_link during impact window
    if (torsoId >= 0 && now < pushArrowUntil) {
      pushArrow.visible = true;
      const tx = data.xpos[torsoId * 3];
      const ty = data.xpos[torsoId * 3 + 1];
      const tz = data.xpos[torsoId * 3 + 2];
      pushArrow.position.set(
        tx - pushArrowDir.x * 0.85,
        ty - pushArrowDir.y * 0.85,
        tz - pushArrowDir.z * 0.85
      );
      pushArrow.quaternion.setFromUnitVectors(yAxis, pushArrowDir);
    } else {
      pushArrow.visible = false;
    }

    // Sync red perturbation box & spring tether
    if (pert.active && pert.bodyId > 0) {
      const bid = pert.bodyId;
      const bx = data.xpos[bid * 3], by = data.xpos[bid * 3 + 1], bz = data.xpos[bid * 3 + 2];
      perturbBox.visible = true;
      if (pert.mode === "translate") {
        perturbBox.position.copy(pert.refPos);
        bodyQuatFromData(bid, perturbBox.quaternion);
        const posAttr = perturbLine.geometry.attributes.position;
        posAttr.setXYZ(0, bx, by, bz);
        posAttr.setXYZ(1, pert.refPos.x, pert.refPos.y, pert.refPos.z);
        posAttr.needsUpdate = true;
        perturbLine.visible = true;
      } else {
        perturbBox.position.set(bx, by, bz);
        perturbBox.quaternion.copy(pert.refQuat);
        perturbLine.visible = false;
      }
    } else {
      perturbBox.visible = false;
      perturbLine.visible = false;
    }

    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

init().catch((err) => {
  console.error(err);
  statusEl.textContent = `Error: ${err.message}`;
});
