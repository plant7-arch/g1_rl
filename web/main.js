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
    fetch("./assets/scene.xml").then((r) => r.text()),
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

  window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  return { renderer, scene, worldGroup, camera, controls, geomMeshes, floor, dir, payloadMesh, pushArrow };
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
    geomMeshes, floor, dir, payloadMesh, pushArrow,
  } = buildScene(model);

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
    // Keep horizontal push inside survivable envelope; damp vertical Z so it doesn't launch/slam
    const mag = (slopeDeg !== 0 || payloadKg > 0 || cmd[0] > 0.8) ? 0.60 : 0.75;
    const vz = Math.max(-0.25, Math.min(0.25, nz * mag * 0.35));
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

  function resetSim() {
    mujoco.mj_resetData(model, data);
    data.qpos[2] = INIT_Z;
    data.qpos[3] = 1; data.qpos[4] = 0; data.qpos[5] = 0; data.qpos[6] = 0;
    for (let i = 0; i < act.length; i++) {
      data.qpos[qadr[i]] = ctrl.home[i];
      data.ctrl[act[i]] = ctrl.home[i];
    }
    applySlope(slopeDeg);
    applyPayload(payloadKg);
    mujoco.mj_forward(model, data);
    ctrl.reset();
    pushArrowUntil = 0;
    pushArrow.visible = false;
    controls.target.set(0, 0, 0.75);
    camera.position.set(2.4, -2.2, 1.35);
  }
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

    document.getElementById("vx-val").textContent = cmd[0].toFixed(2);
    document.getElementById("vy-val").textContent = cmd[1].toFixed(2);
    document.getElementById("wz-val").textContent = cmd[2].toFixed(2);
    const roundedSlope = Math.round(slopeDeg);
    document.getElementById("slope-val").textContent = roundedSlope > 0 ? `+${roundedSlope}` : String(roundedSlope);
    document.getElementById("payload-val").textContent = String(Math.round(payloadKg));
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
  let clickDown = null;

  renderer.domElement.addEventListener("pointerdown", (e) => {
    if (e.button === 0) clickDown = { x: e.clientX, y: e.clientY };
  });

  renderer.domElement.addEventListener("pointerup", (e) => {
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

  window.addEventListener("keydown", (e) => {
    if (e.key === "ArrowUp" || e.key === "w" || e.key === "W") cmd[0] = Math.min(1.0, cmd[0] + 0.1);
    else if (e.key === "ArrowDown" || e.key === "s" || e.key === "S") cmd[0] = Math.max(-0.5, cmd[0] - 0.1);
    else if (e.key === "ArrowLeft" || e.key === "a" || e.key === "A") cmd[2] = Math.min(1.0, cmd[2] + 0.15);
    else if (e.key === "ArrowRight" || e.key === "d" || e.key === "D") cmd[2] = Math.max(-1.0, cmd[2] - 0.15);
    else if (e.key === "q" || e.key === "Q") cmd[1] = Math.min(0.5, cmd[1] + 0.1);
    else if (e.key === "e" || e.key === "E") cmd[1] = Math.max(-0.5, cmd[1] - 0.1);
    else if (e.key === " ") { e.preventDefault(); cmd[0] = cmd[1] = cmd[2] = 0; }
    else if (e.key === "p" || e.key === "P") triggerPush();
    else if (e.key === "g" || e.key === "G") applySlope(slopeDeg === 0 ? 9 : slopeDeg > 0 ? -9 : 0);
    else if (e.key === "b" || e.key === "B") applyPayload(payloadKg > 0 ? 0 : 12);
    else if (e.key === "r" || e.key === "R") resetSim();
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
      const targets = await ctrl.step(gyro, grav, cmd, jp, jv);
      for (let i = 0; i < act.length; i++) data.ctrl[act[i]] = targets[i];
      if (pendingPush) {
        data.qvel[0] += pendingPush[0];
        data.qvel[1] += pendingPush[1];
        data.qvel[2] += pendingPush[2];
        pendingPush = null;
      }
      for (let s = 0; s < nSub; s++) mujoco.mj_step(model, data);

      const upZ = 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
      if (data.qpos[2] < 0.45 || upZ < 0.4) resetSim();
      stepping = false;
    }

    // Sync visuals, follow pelvis, and snap infinite floor + shadow frustum
    const px = data.qpos[0], py = data.qpos[1];
    const dx = px - controls.target.x, dy = py - controls.target.y;
    controls.target.x = px;
    controls.target.y = py;
    camera.position.x += dx;
    camera.position.y += dy;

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

    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

init().catch((err) => {
  console.error(err);
  statusEl.textContent = `Error: ${err.message}`;
});
