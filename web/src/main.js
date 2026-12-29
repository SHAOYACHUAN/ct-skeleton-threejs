import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

/* ------------------------------------------------------------------ */
/*  constants / UI state                                               */
/* ------------------------------------------------------------------ */

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const WINDOWS = {
  bone: { low: -450, high: 1050, label: '骨窗' },
  soft: { low: -160, high: 240, label: '软组织窗' },
};

const ui = {
  mode: 'skeleton',
  windowKey: 'bone',
  slice: 0,
  playing: false,
  autoRotate: false,
  wireframe: false,
  slicePlane: false,
  stack: { count: 180, spread: 1.0, opacity: 0.4 },
  volumeMode: { threshold: 260, steps: 140, soft: true, boneMask: false },
};

const state = {
  meta: null,
  dataBase: './data/',
  caseId: null,
  data: null,
  nx: 0, ny: 0, nz: 0,
  W: 0, H: 0, D: 0,
  huMin: -1024, huMax: 1800,
  ready: false,
  skeletonRoot: null,
  skeletonError: null,
  volumeError: null,
  stackPlanes: [],
  stackBuilt: false,
  slicePlaneMesh: null,
  slicePlaneTex: null,
  slicePlaneMat: null,
  volumeMesh: null,
  volumeMat: null,
  volTex: null,
  boneMaskTex: null,
  boneMaskData: null,
  boneMaskPromise: null,
  boneMaskError: null,
  boneMaskPrevThreshold: null,
  boneMaskPrevSoft: null,
  compareOpen: false,
  uploadOpen: false,
  boneMat: null,
  quadGeom: null,
  glow: null,
  progress: { volLoaded: 0, volTotal: 1, skLoaded: 0, skTotal: 1 },
};

/* ------------------------------------------------------------------ */
/*  shaders                                                            */
/* ------------------------------------------------------------------ */

const PLANE_VS = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const PLANE_FS = /* glsl */ `
precision highp float;
uniform sampler2D uSlice;
uniform float uHuMin;
uniform float uHuMax;
uniform float uWinLow;
uniform float uWinHigh;
uniform float uOpacity;
uniform float uHighlight;
varying vec2 vUv;

void main() {
  float raw = texture2D(uSlice, vUv).r;
  float hu = mix(uHuMin, uHuMax, raw);
  float t = clamp((hu - uWinLow) / (uWinHigh - uWinLow), 0.0, 1.0);
  t = pow(t, 0.85);
  float body = smoothstep(0.015, 0.12, t);
  float alpha = uOpacity * body;
  vec3 softCol = vec3(0.36, 0.49, 0.63);
  vec3 boneCol = vec3(1.0, 0.93, 0.78);
  vec3 col = mix(softCol, boneCol, smoothstep(0.34, 0.78, t));
  col = mix(col, vec3(0.40, 0.83, 1.0), uHighlight * 0.8);
  alpha = min(1.0, alpha + uHighlight * 0.22 * body);
  gl_FragColor = vec4(col * (0.34 + 0.66 * t), alpha);
}
`;

const VOL_VS = /* glsl */ `
out vec3 vWorldPos;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vWorldPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}
`;

const VOL_FS = /* glsl */ `
precision highp float;
precision highp sampler3D;

uniform sampler3D uVolume;
uniform sampler3D uBoneMask;
uniform vec3 uHalf;
uniform vec3 uTexel;
uniform float uHuMin;
uniform float uHuMax;
uniform float uThreshold;
uniform float uSteps;
uniform float uSoft;
uniform float uUseMask;
uniform vec3 uBoneColor;
uniform vec3 uSoftColor;

in vec3 vWorldPos;
out vec4 outColor;

const int MAX_STEPS = 256;

void main() {
  vec3 ro = cameraPosition;
  vec3 rd = normalize(vWorldPos - ro);

  vec3 inv = 1.0 / rd;
  vec3 t0 = (-uHalf - ro) * inv;
  vec3 t1 = ( uHalf - ro) * inv;
  vec3 tmin = min(t0, t1);
  vec3 tmax = max(t0, t1);
  float tNear = max(max(tmin.x, tmin.y), tmin.z);
  float tFar = min(min(tmax.x, tmax.y), tmax.z);
  tNear = max(tNear, 0.0);
  if (tNear >= tFar) { discard; }

  int steps = int(uSteps);
  float dt = (tFar - tNear) / float(steps);
  float t = tNear + dt * 0.5;

  vec4 acc = vec4(0.0);
  vec3 lightDir = normalize(vec3(0.55, 0.9, 0.7));
  vec3 viewDir = -rd;

  for (int i = 0; i < MAX_STEPS; i++) {
    if (i >= steps) break;
    vec3 p = ro + rd * t;
    // world (x right, y up, z anterior) -> texture (u=col, v=row, w=slice)
    vec3 uvw = vec3(p.x / uHalf.x, -p.z / uHalf.z, p.y / uHalf.y) * 0.5 + 0.5;
    float raw = texture(uVolume, uvw).r;
    float hu = mix(uHuMin, uHuMax, raw);

    float boneRaw = smoothstep(uThreshold - 60.0, uThreshold + 180.0, hu);
    // The mask file stores 0/1 per voxel, while a normalized R8 texture returns
    // 0..1 over 255 levels. Scale it back to 0/1 before thresholding.
    float maskValue = texture(uBoneMask, uvw).r * 255.0;
    float maskGate = mix(1.0, smoothstep(0.25, 0.75, maskValue), uUseMask);
    float bone = boneRaw * maskGate;
    float soft = smoothstep(-420.0, -160.0, hu) * (1.0 - smoothstep(70.0, 160.0, hu)) * (1.0 - bone);
    float density = bone * 0.55 + soft * uSoft * 0.0016;

    if (density > 0.0002) {
      float alpha = 1.0 - exp(-density * dt);
      vec3 shaded = uSoftColor * 0.8;
      if (bone > 0.005) {
        vec3 g = vec3(
          texture(uVolume, uvw + vec3(uTexel.x, 0.0, 0.0)).r - texture(uVolume, uvw - vec3(uTexel.x, 0.0, 0.0)).r,
          texture(uVolume, uvw + vec3(0.0, uTexel.y, 0.0)).r - texture(uVolume, uvw - vec3(0.0, uTexel.y, 0.0)).r,
          texture(uVolume, uvw + vec3(0.0, 0.0, uTexel.z)).r - texture(uVolume, uvw - vec3(0.0, 0.0, uTexel.z)).r
        );
        vec3 n = normalize(vec3(-g.x, -g.z, g.y) + vec3(1e-7));
        float diff = max(dot(n, lightDir), 0.0);
        float back = max(dot(n, normalize(vec3(-0.6, 0.25, 0.8))), 0.0);
        float spec = pow(max(dot(n, normalize(lightDir + viewDir)), 0.0), 30.0);
        vec3 lit = uBoneColor * (0.26 + 0.82 * diff + 0.2 * back) + vec3(1.0, 0.96, 0.88) * spec * 0.45;
        // Color by whether this is bone, not by its opacity weight.  Using the
        // opacity weight here made thin / low-density bone inherit the blue
        // soft-tissue base color (especially with the AI mask at 120 HU).
        float boneTone = smoothstep(0.0005, 0.015, bone);
        shaded = mix(shaded, lit, boneTone);
      }
      acc.rgb += (1.0 - acc.a) * alpha * shaded;
      acc.a += (1.0 - acc.a) * alpha;
      if (acc.a > 0.985) break;
    }
    t += dt;
  }
  if (acc.a < 0.01) discard;
  outColor = vec4(acc.rgb, acc.a);
}
`;

/* ------------------------------------------------------------------ */
/*  renderer / scene                                                   */
/* ------------------------------------------------------------------ */

const canvas = $('#scene');
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
} catch (err) {
  showFatal('无法初始化 WebGL', String(err && err.message ? err.message : err));
  throw err;
}

if (!renderer.capabilities.isWebGL2) {
  showFatal('需要 WebGL2 支持', '体绘制模式使用 3D 纹理，请使用支持 WebGL2 的现代浏览器。');
  throw new Error('WebGL2 required');
}

renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setClearColor(0x000000, 0);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 20, 40000);
camera.position.set(1400, 400, 3400);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.075;
controls.rotateSpeed = 0.65;
controls.zoomSpeed = 0.85;
controls.panSpeed = 0.7;
controls.minDistance = 500;
controls.maxDistance = 16000;
controls.autoRotateSpeed = 1.15;
controls.target.set(0, 0, 0);
controls.update();

const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;
pmrem.dispose();

scene.add(new THREE.HemisphereLight(0xbfd8ff, 0x1a120b, 0.5));
const keyLight = new THREE.DirectionalLight(0xfff2e0, 2.1);
keyLight.position.set(2400, 3600, 3200);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0x6fb7ff, 1.6);
rimLight.position.set(-3000, 1400, -2400);
scene.add(rimLight);
const fillLight = new THREE.DirectionalLight(0xffb37a, 0.6);
fillLight.position.set(-1600, -1200, 2600);
scene.add(fillLight);

const modelGroup = new THREE.Group();
scene.add(modelGroup);
const skeletonGroup = new THREE.Group();
const stackGroup = new THREE.Group();
const volumeGroup = new THREE.Group();
modelGroup.add(skeletonGroup, stackGroup, volumeGroup);
stackGroup.visible = false;
volumeGroup.visible = false;

state.boneMat = new THREE.MeshPhysicalMaterial({
  color: 0xdccdb0,
  roughness: 0.62,
  metalness: 0.02,
  clearcoat: 0.2,
  clearcoatRoughness: 0.45,
  envMapIntensity: 0.65,
  emissive: new THREE.Color(0x1a1208),
  emissiveIntensity: 0.22,
  side: THREE.DoubleSide,
});

/* soft glow under the model */
function makeRadialTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 256;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(128, 128, 4, 128, 128, 128);
  g.addColorStop(0, 'rgba(105, 165, 255, 0.42)');
  g.addColorStop(0.38, 'rgba(70, 120, 215, 0.2)');
  g.addColorStop(0.7, 'rgba(35, 65, 130, 0.07)');
  g.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

state.glow = new THREE.Mesh(
  new THREE.PlaneGeometry(1, 1),
  new THREE.MeshBasicMaterial({
    map: makeRadialTexture(),
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.75,
  })
);
state.glow.rotation.x = -Math.PI / 2;
state.glow.renderOrder = -2;
scene.add(state.glow);

/* ------------------------------------------------------------------ */
/*  geometry helpers                                                   */
/* ------------------------------------------------------------------ */

function makeQuadGeometry(W, D) {
  const g = new THREE.BufferGeometry();
  const hw = W / 2;
  const hd = D / 2;
  // v=0 is the first texture row (anterior), which sits at z = +D/2
  g.setAttribute('position', new THREE.Float32BufferAttribute([
    -hw, 0, hd,
     hw, 0, hd,
     hw, 0, -hd,
    -hw, 0, -hd,
  ], 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.computeVertexNormals();
  return g;
}

function plainPlaneMaterial(tex, opacity) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uSlice: { value: tex },
      uHuMin: { value: state.huMin },
      uHuMax: { value: state.huMax },
      uWinLow: { value: WINDOWS[ui.windowKey].low },
      uWinHigh: { value: WINDOWS[ui.windowKey].high },
      uOpacity: { value: opacity },
      uHighlight: { value: 0 },
    },
    vertexShader: PLANE_VS,
    fragmentShader: PLANE_FS,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
}

function makeSliceTexture(idx) {
  const area = state.nx * state.ny;
  const tex = new THREE.DataTexture(
    state.data.subarray(idx * area, (idx + 1) * area),
    state.nx,
    state.ny,
    THREE.RedFormat,
    THREE.UnsignedByteType
  );
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

/* ------------------------------------------------------------------ */
/*  data loading                                                       */
/* ------------------------------------------------------------------ */

function updateLoading(status) {
  const p = state.progress;
  const fv = p.volTotal > 0 ? Math.min(1, p.volLoaded / p.volTotal) : 0;
  const fs = p.skTotal > 0 ? Math.min(1, p.skLoaded / p.skTotal) : 0;
  const overall = Math.min(1, fv * 0.7 + fs * 0.3);
  const bar = $('#loading-fill');
  if (bar) bar.style.width = (overall * 100).toFixed(1) + '%';
  const st = $('#loading-status');
  if (st) st.textContent = status + ' · ' + Math.round(overall * 100) + '%';
}

async function loadVolume(meta) {
  const url = state.dataBase + meta.volume.file;
  state.progress.volTotal = meta.volume.bytes || 1;
  const res = await fetch(url);
  if (!res.ok) throw new Error('volume.bin HTTP ' + res.status);
  state.progress.volTotal = Number(res.headers.get('content-length')) || meta.volume.bytes || 1;

  const reader = res.body.getReader();
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.length;
    state.progress.volLoaded = loaded;
    updateLoading('正在载入 CT 体积数据');
  }
  const out = new Uint8Array(loaded);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function makeMaskTexture(data, nx, ny, nz) {
  const tex = new THREE.Data3DTexture(data, nx, ny, nz);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  return tex;
}

async function loadBoneMask(meta) {
  const info = meta.bone_mask;
  const res = await fetch(state.dataBase + info.file);
  if (!res.ok) throw new Error('bone_mask.bin HTTP ' + res.status);
  const buf = await res.arrayBuffer();
  const [nx, ny, nz] = info.dims;
  if (buf.byteLength !== nx * ny * nz) {
    throw new Error(`bone_mask.bin size ${buf.byteLength} != ${nx * ny * nz}`);
  }
  return { data: new Uint8Array(buf), nx, ny, nz };
}

async function ensureBoneMask() {
  if (state.boneMaskData && state.boneMaskTex) return true;
  if (!state.boneMaskPromise) {
    state.boneMaskPromise = (async () => {
      if (!state.meta.bone_mask) throw new Error('AI bone mask metadata is missing');
      const mask = await loadBoneMask(state.meta);
      if (mask.nx !== state.nx || mask.ny !== state.ny || mask.nz !== state.nz) {
        throw new Error('bone mask dimensions do not match the CT volume');
      }
      state.boneMaskData = mask.data;
      state.boneMaskTex = makeMaskTexture(mask.data, mask.nx, mask.ny, mask.nz);
      if (state.volumeMat) state.volumeMat.uniforms.uBoneMask.value = state.boneMaskTex;
      state.boneMaskError = null;
      if (state.compareOpen) drawCompare();
      return true;
    })().finally(() => { state.boneMaskPromise = null; });
  }
  return state.boneMaskPromise;
}

function loadSkeleton(meta) {
  return new Promise((resolve, reject) => {
    const loader = new GLTFLoader();
    state.progress.skTotal = 1;
    const override = new URLSearchParams(location.search).get('skeleton');
    loader.load(
      state.dataBase + (override || meta.skeleton.file),
      (gltf) => resolve(gltf),
      (ev) => {
        state.progress.skLoaded = ev.loaded || 0;
        if (ev.total) state.progress.skTotal = ev.total;
        else state.progress.skTotal = Math.max(state.progress.skLoaded, 1);
        updateLoading('正在载入骨骼网格');
      },
      (err) => reject(err)
    );
  });
}

function setupSkeleton(gltf) {
  const root = gltf.scene;
  root.traverse((o) => {
    if (o.isMesh) {
      o.material = state.boneMat;
      if (o.geometry && !o.geometry.attributes.normal) o.geometry.computeVertexNormals();
      o.frustumCulled = false;
    }
  });
  skeletonGroup.add(root);
  state.skeletonRoot = root;
  state.skeletonError = null;
}

/* ------------------------------------------------------------------ */
/*  stack view                                                         */
/* ------------------------------------------------------------------ */

function disposeStack() {
  for (const child of Array.from(stackGroup.children)) {
    stackGroup.remove(child);
    if (child.material) {
      const tex = child.material.uniforms && child.material.uniforms.uSlice && child.material.uniforms.uSlice.value;
      if (tex) tex.dispose();
      child.material.dispose();
    }
  }
  state.stackPlanes = [];
}

function buildStack() {
  if (!state.data) return;
  disposeStack();

  const count = Math.max(2, ui.stack.count);
  const indices = [];
  for (let i = 0; i < count; i++) indices.push(Math.round((i * (state.nz - 1)) / (count - 1)));
  const unique = Array.from(new Set(indices));

  for (const idx of unique) {
    const tex = makeSliceTexture(idx);
    const mat = plainPlaneMaterial(tex, ui.stack.opacity);
    const mesh = new THREE.Mesh(state.quadGeom, mat);
    mesh.position.y = ((idx + 0.5) / state.nz - 0.5) * state.H * ui.stack.spread;
    mesh.renderOrder = 10 + idx;
    mesh.userData.sliceIndex = idx;
    stackGroup.add(mesh);
    state.stackPlanes.push({ mesh, mat, idx });
  }
  state.stackBuilt = true;
  updateStackHighlight();
}

function updateStackSpread() {
  for (const p of state.stackPlanes) {
    p.mesh.position.y = ((p.idx + 0.5) / state.nz - 0.5) * state.H * ui.stack.spread;
  }
  updateGlow();
}

function updateStackHighlight() {
  if (!state.stackPlanes.length) return;
  let best = null;
  let bestD = Infinity;
  for (const p of state.stackPlanes) {
    const d = Math.abs(p.idx - ui.slice);
    if (d < bestD) {
      bestD = d;
      best = p;
    }
  }
  for (const p of state.stackPlanes) p.mat.uniforms.uHighlight.value = p === best ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/*  volume ray marching                                                */
/* ------------------------------------------------------------------ */

function buildVolumeMesh() {
  if (!state.data || state.volumeMesh) return;

  const tex = new THREE.Data3DTexture(state.data, state.nx, state.ny, state.nz);
  tex.format = THREE.RedFormat;
  tex.type = THREE.UnsignedByteType;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.wrapR = THREE.ClampToEdgeWrapping;
  tex.unpackAlignment = 1;
  tex.needsUpdate = true;
  state.volTex = tex;

  // WebGL needs a bound 3D texture for the mask sampler even when the mask is off.
  const maskTex = state.boneMaskTex || makeMaskTexture(new Uint8Array([0]), 1, 1, 1);

  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: {
      uVolume: { value: tex },
      uBoneMask: { value: maskTex },
      uHalf: { value: new THREE.Vector3(state.W / 2, state.H / 2, state.D / 2) },
      uTexel: { value: new THREE.Vector3(1 / state.nx, 1 / state.ny, 1 / state.nz) },
      uHuMin: { value: state.huMin },
      uHuMax: { value: state.huMax },
      uThreshold: { value: ui.volumeMode.threshold },
      uSteps: { value: ui.volumeMode.steps },
      uSoft: { value: ui.volumeMode.soft ? 1 : 0 },
      uUseMask: { value: ui.volumeMode.boneMask ? 1 : 0 },
      uBoneColor: { value: new THREE.Color(0.95, 0.89, 0.77) },
      uSoftColor: { value: new THREE.Color(0.33, 0.52, 0.72) },
    },
    vertexShader: VOL_VS,
    fragmentShader: VOL_FS,
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.BackSide,
    premultipliedAlpha: true,
  });

  const mesh = new THREE.Mesh(new THREE.BoxGeometry(state.W, state.H, state.D), mat);
  mesh.renderOrder = 5;
  volumeGroup.add(mesh);
  state.volumeMesh = mesh;
  state.volumeMat = mat;
}

/* ------------------------------------------------------------------ */
/*  2D slice widget                                                    */
/* ------------------------------------------------------------------ */

const sliceCanvas = $('#slice-canvas');
let sliceCtx = null;
let sliceImage = null;

function initSliceWidget() {
  sliceCanvas.width = state.nx;
  sliceCanvas.height = state.ny;
  sliceCtx = sliceCanvas.getContext('2d');
  sliceImage = sliceCtx.createImageData(state.nx, state.ny);
}

function drawSlice(idx) {
  if (!state.data || !sliceCtx) return;
  const win = WINDOWS[ui.windowKey];
  const area = state.nx * state.ny;
  const offset = idx * area;
  const src = state.data;
  const img = sliceImage.data;
  const huMin = state.huMin;
  const huRange = state.huMax - huMin;
  const inv = 255 / (win.high - win.low);

  for (let i = 0, p = offset, j = 0; i < area; i++, p++, j += 4) {
    const hu = (src[p] / 255) * huRange + huMin;
    let v = (hu - win.low) * inv;
    v = v < 0 ? 0 : v > 255 ? 255 : v;
    img[j] = v;
    img[j + 1] = v;
    img[j + 2] = v;
    img[j + 3] = 255;
  }
  sliceCtx.putImageData(sliceImage, 0, 0);
}

function ensureSlicePlane() {
  if (state.slicePlaneMesh) return;
  const tex = makeSliceTexture(ui.slice);
  const mat = plainPlaneMaterial(tex, 0.92);
  const mesh = new THREE.Mesh(state.quadGeom, mat);
  mesh.position.y = ((ui.slice + 0.5) / state.nz - 0.5) * state.H;
  mesh.visible = false;
  mesh.renderOrder = 3;
  skeletonGroup.add(mesh);
  state.slicePlaneMesh = mesh;
  state.slicePlaneTex = tex;
  state.slicePlaneMat = mat;
}

function updateSlicePlane(idx) {
  if (!state.slicePlaneMesh) return;
  const area = state.nx * state.ny;
  state.slicePlaneTex.image.data.set(state.data.subarray(idx * area, (idx + 1) * area));
  state.slicePlaneTex.needsUpdate = true;
  state.slicePlaneMesh.position.y = ((idx + 0.5) / state.nz - 0.5) * state.H;
}

function setSlice(idx) {
  if (!state.data) return;
  const nz = state.nz;
  idx = Math.max(0, Math.min(nz - 1, Math.round(idx)));
  ui.slice = idx;

  const slider = $('#range-slice');
  if (slider && Number(slider.value) !== idx) slider.value = String(idx);

  drawSlice(idx);

  const frame = state.meta.frame;
  const z = frame.z_min_mm + (idx / Math.max(1, nz - 1)) * (frame.z_max_mm - frame.z_min_mm);
  const label = $('#slice-label');
  if (label) label.textContent = `第 ${idx + 1} / ${nz} 层`;
  const pos = $('#slice-position');
  if (pos) pos.textContent = `z = ${z >= 0 ? '+' : ''}${z.toFixed(0)} mm`;

  if (state.stackPlanes.length) updateStackHighlight();
  if (state.slicePlaneMesh && state.slicePlaneMesh.visible) updateSlicePlane(idx);
  if (state.compareOpen) drawCompare();
}

function setWindow(key) {
  if (!WINDOWS[key]) return;
  ui.windowKey = key;
  $$('#window-seg button').forEach((b) => b.classList.toggle('active', b.dataset.window === key));
  const win = WINDOWS[key];
  const apply = (mat) => {
    if (!mat) return;
    mat.uniforms.uWinLow.value = win.low;
    mat.uniforms.uWinHigh.value = win.high;
  };
  for (const p of state.stackPlanes) apply(p.mat);
  apply(state.slicePlaneMat);
  const label = $('#slice-window-label');
  if (label) label.textContent = win.label;
  if (state.data) drawSlice(ui.slice);
  if (state.compareOpen) drawCompare();
}

function setVolumeThreshold(v) {
  ui.volumeMode.threshold = v;
  const slider = $('#range-threshold');
  if (slider && Number(slider.value) !== v) slider.value = String(v);
  const out = $('#out-threshold');
  if (out) out.textContent = v + ' HU';
  if (state.volumeMat) state.volumeMat.uniforms.uThreshold.value = v;
}

/* ------------------------------------------------------------------ */
/*  input / reconstruction comparison window                           */
/* ------------------------------------------------------------------ */

function drawCompare() {
  if (!state.compareOpen || !state.data) return;
  const idx = ui.slice;
  const area = state.nx * state.ny;
  const raw = state.data.subarray(idx * area, (idx + 1) * area);
  const span = state.huMax - state.huMin;
  const win = WINDOWS[ui.windowKey] || WINDOWS.bone;

  const left = $('#compare-left');
  const leftCtx = left.getContext('2d');
  const leftImg = leftCtx.createImageData(state.nx, state.ny);
  const boneWin = WINDOWS.bone;
  for (let i = 0; i < area; i++) {
    const hu = state.huMin + (raw[i] / 255) * span;
    let t = (hu - win.low) / (win.high - win.low);
    t = Math.max(0, Math.min(1, t));
    t = Math.pow(t, 0.85);
    const g = Math.round(t * 255);
    const j = i * 4;
    leftImg.data[j] = g;
    leftImg.data[j + 1] = g;
    leftImg.data[j + 2] = g;
    leftImg.data[j + 3] = 255;
  }
  leftCtx.putImageData(leftImg, 0, 0);

  const right = $('#compare-right');
  const rightCtx = right.getContext('2d');
  const rightImg = rightCtx.createImageData(state.nx, state.ny);
  if (state.boneMaskData) {
    const maskOffset = idx * area;
    const mask = state.boneMaskData;
    for (let i = 0; i < area; i++) {
      const j = i * 4;
      if (mask[maskOffset + i] === 0) continue;
      const hu = state.huMin + (raw[i] / 255) * span;
      let t = (hu - boneWin.low) / (boneWin.high - boneWin.low);
      t = Math.max(0, Math.min(1, t));
      t = Math.pow(t, 0.85);
      const v = Math.round(t * 255);
      rightImg.data[j] = v;
      rightImg.data[j + 1] = Math.round(v * 0.92);
      rightImg.data[j + 2] = Math.round(v * 0.77);
      rightImg.data[j + 3] = 255;
    }
  }
  rightCtx.putImageData(rightImg, 0, 0);

  const range = $('#compare-range');
  if (range) {
    range.max = String(state.nz - 1);
    range.value = String(idx);
  }
  const sliceLabel = $('#compare-slice');
  if (sliceLabel) sliceLabel.textContent = String(idx + 1);
  const leftNote = $('#compare-left-note');
  if (leftNote) leftNote.textContent = win.label;
  const rightNote = $('#compare-right-note');
  if (rightNote) rightNote.textContent = state.boneMaskData ? '同层 · 混合骨掩膜' : '等待 AI 掩膜';
  const loading = $('#compare-loading');
  if (loading && state.boneMaskData) loading.hidden = true;
}

function openCompare() {
  if (!state.ready) return;
  const modal = $('#compare-modal');
  if (!modal) return;
  state.compareOpen = true;
  modal.hidden = false;
  const loading = $('#compare-loading');
  if (loading) {
    loading.hidden = Boolean(state.boneMaskData);
    loading.textContent = '正在加载 AI 骨掩膜…';
  }
  drawCompare();
  if (!state.boneMaskData) {
    ensureBoneMask()
      .then(() => {
        if (!state.compareOpen) return;
        if (loading) loading.hidden = true;
        drawCompare();
      })
      .catch((err) => {
        state.boneMaskError = err;
        if (loading) {
          loading.hidden = false;
          loading.textContent = 'AI 骨掩膜加载失败';
        }
      });
  }
  const close = $('#compare-close');
  if (close) close.focus();
}

function closeCompare() {
  const modal = $('#compare-modal');
  if (modal) modal.hidden = true;
  state.compareOpen = false;
}

/* ------------------------------------------------------------------ */
/*  upload a new CT case                                               */
/* ------------------------------------------------------------------ */

let uploadJobId = null;
let uploadPollTimer = 0;

function setUploadProgress(fraction) {
  const fill = $('#upload-fill');
  if (fill) fill.style.width = Math.round(Math.max(0, Math.min(1, fraction)) * 100) + '%';
}

function setUploadBusy(busy) {
  const start = $('#upload-start');
  const file = $('#upload-file');
  if (start) start.disabled = busy;
  if (file) file.disabled = busy;
}

function setUploadStatus(text) {
  const el = $('#upload-status');
  if (el) el.textContent = text;
}

async function pollUpload() {
  if (!uploadJobId) return;
  clearTimeout(uploadPollTimer);
  try {
    const res = await fetch('/api/cases/' + encodeURIComponent(uploadJobId), { cache: 'no-store' });
    if (!res.ok) throw new Error('status HTTP ' + res.status);
    const job = await res.json();
    setUploadStatus(job.message || job.state || '处理中…');
    if (job.state === 'done') {
      setUploadBusy(false);
      setUploadProgress(1);
      const open = $('#upload-open');
      if (open) {
        open.hidden = false;
        open.href = job.result || ('/?case=' + uploadJobId);
      }
      return;
    }
    if (job.state === 'error') {
      setUploadBusy(false);
      return;
    }
    uploadPollTimer = setTimeout(pollUpload, 2000);
  } catch (err) {
    setUploadBusy(false);
    setUploadStatus('查询任务状态失败：' + String(err && err.message ? err.message : err));
  }
}

function startUpload() {
  const fileInput = $('#upload-file');
  const file = fileInput && fileInput.files && fileInput.files[0];
  if (!file) {
    setUploadStatus('请先选择 CT 文件。');
    return;
  }
  const name = file.name.toLowerCase();
  if (!(name.endsWith('.zip') || name.endsWith('.nii') || name.endsWith('.nii.gz'))) {
    setUploadStatus('只支持 DICOM 压缩包 (.zip) 或 NIfTI (.nii / .nii.gz)。');
    return;
  }
  if (file.size > 2 * 1024 * 1024 * 1024) {
    setUploadStatus('文件超过 2 GB 上限。');
    return;
  }
  clearTimeout(uploadPollTimer);
  uploadJobId = null;
  setUploadBusy(true);
  setUploadProgress(0);
  setUploadStatus('正在上传…');
  const open = $('#upload-open');
  if (open) open.hidden = true;

  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload?filename=' + encodeURIComponent(file.name));
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      setUploadProgress(e.loaded / e.total);
      setUploadStatus('正在上传 ' + Math.round((e.loaded / e.total) * 100) + '%');
    }
  };
  xhr.onload = () => {
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* noop */ }
    if (xhr.status !== 200 || !data.case_id) {
      setUploadBusy(false);
      setUploadStatus('上传失败：' + (data.error || ('HTTP ' + xhr.status)));
      return;
    }
    uploadJobId = data.case_id;
    setUploadProgress(1);
    setUploadStatus('上传完成，后台开始重建 3D 骨骼…');
    pollUpload();
  };
  xhr.onerror = () => {
    setUploadBusy(false);
    setUploadStatus('上传失败：网络错误');
  };
  xhr.send(file);
}

function openUpload() {
  if (!state.ready) return;
  const modal = $('#upload-modal');
  if (!modal) return;
  state.uploadOpen = true;
  modal.hidden = false;
  const close = $('#upload-close');
  if (close) close.focus();
}

function closeUpload() {
  const modal = $('#upload-modal');
  if (modal) modal.hidden = true;
  state.uploadOpen = false;
}

/* ------------------------------------------------------------------ */
/*  camera / modes                                                     */
/* ------------------------------------------------------------------ */

function fitView() {
  if (!state.ready) return;
  const height = state.H * (ui.mode === 'stack' ? ui.stack.spread : 1);
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const tan = Math.tan(vFov / 2);
  const distH = (height * 0.5 / tan) * 1.14;
  const width = Math.max(state.W, state.D) * (ui.mode === 'stack' ? 1.2 : 1.06);
  const distW = (width * 0.5 / (tan * Math.max(camera.aspect, 0.3))) * 1.12;
  const dist = Math.max(distH, distW);

  const dir =
    ui.mode === 'stack'
      ? new THREE.Vector3(0.42, 0.3, 0.86).normalize()
      : new THREE.Vector3(0.38, 0.24, 0.9).normalize();
  camera.position.copy(dir.multiplyScalar(dist));
  controls.target.set(0, 0, 0);
  camera.near = Math.max(10, dist * 0.02);
  camera.far = dist * 12 + 6000;
  camera.updateProjectionMatrix();
  controls.minDistance = dist * 0.1;
  controls.maxDistance = dist * 4.5;
  controls.update();
}

function updateGlow() {
  if (!state.glow || !state.W) return;
  const spread = ui.mode === 'stack' ? ui.stack.spread : 1;
  state.glow.position.y = -state.H * 0.5 * spread - 14;
  state.glow.scale.set(Math.max(state.W, state.D) * 2.1, state.D * 2.5, 1);
}

/* when the axial CT plane is shown from a low camera, lift the view a little
   so the plane is actually visible (a horizontal plane seen edge-on is a line) */
function elevateViewForSlicePlane() {
  const offset = camera.position.clone().sub(controls.target);
  const dist = offset.length();
  if (dist < 1) return;
  const elevation = offset.y / dist;
  if (elevation >= 0.34) return;
  const azimuth = new THREE.Vector3(offset.x, 0, offset.z);
  if (azimuth.lengthSq() < 1e-6) azimuth.set(0, 0, 1);
  azimuth.normalize();
  const dir = new THREE.Vector3(azimuth.x * 0.92, 0.38, azimuth.z * 0.92).normalize();
  camera.position.copy(controls.target).add(dir.multiplyScalar(dist));
  controls.update();
}

function setAutoRotate(v) {
  ui.autoRotate = v;
  controls.autoRotate = v;
  for (const id of ['toggle-rotate', 'toggle-stack-rotate', 'toggle-vol-rotate']) {
    const el = document.getElementById(id);
    if (el) el.checked = v;
  }
}

function setMode(mode) {
  if (!['skeleton', 'stack', 'volume'].includes(mode)) return;
  if (!state.ready) return;
  if (mode === 'stack' && !state.stackBuilt) buildStack();
  if (mode === 'volume' && !state.volumeMesh) buildVolumeMesh();

  ui.mode = mode;
  $$('.mode').forEach((b) => {
    const active = b.dataset.mode === mode;
    b.classList.toggle('active', active);
    b.setAttribute('aria-selected', active ? 'true' : 'false');
  });
  $$('.controls').forEach((el) => {
    el.hidden = el.dataset.mode !== mode;
  });

  skeletonGroup.visible = mode === 'skeleton';
  stackGroup.visible = mode === 'stack';
  volumeGroup.visible = mode === 'volume';

  if (state.slicePlaneMesh) state.slicePlaneMesh.visible = mode === 'skeleton' && ui.slicePlane;

  updateGlow();
  fitView();
}

/* ------------------------------------------------------------------ */
/*  UI bindings                                                        */
/* ------------------------------------------------------------------ */

let stackTimer = 0;
function scheduleStackRebuild(delay = 120) {
  clearTimeout(stackTimer);
  stackTimer = setTimeout(() => {
    if (ui.mode === 'stack') buildStack();
  }, delay);
}

function bindUI() {
  $$('.mode').forEach((btn) => btn.addEventListener('click', () => setMode(btn.dataset.mode)));

  const rotateToggles = ['toggle-rotate', 'toggle-stack-rotate', 'toggle-vol-rotate'];
  for (const id of rotateToggles) {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', () => setAutoRotate(el.checked));
  }

  $('#toggle-wireframe').addEventListener('change', (e) => {
    ui.wireframe = e.target.checked;
    state.boneMat.wireframe = ui.wireframe;
  });

  $('#toggle-sliceplane').addEventListener('change', (e) => {
    ui.slicePlane = e.target.checked;
    if (ui.slicePlane) {
      ensureSlicePlane();
      updateSlicePlane(ui.slice);
      if (ui.mode === 'skeleton') elevateViewForSlicePlane();
    }
    if (state.slicePlaneMesh) state.slicePlaneMesh.visible = ui.mode === 'skeleton' && ui.slicePlane;
  });

  // stack controls
  const countEl = $('#range-plane-count');
  countEl.addEventListener('input', () => {
    ui.stack.count = Number(countEl.value);
    $('#out-plane-count').textContent = String(ui.stack.count);
    scheduleStackRebuild();
  });
  countEl.addEventListener('change', () => {
    ui.stack.count = Number(countEl.value);
    $('#out-plane-count').textContent = String(ui.stack.count);
    if (ui.mode === 'stack') buildStack();
  });

  const spreadEl = $('#range-spread');
  spreadEl.addEventListener('input', () => {
    ui.stack.spread = Number(spreadEl.value);
    $('#out-spread').textContent = ui.stack.spread.toFixed(2) + '×';
    updateStackSpread();
  });
  spreadEl.addEventListener('change', () => {
    ui.stack.spread = Number(spreadEl.value);
    fitView();
  });

  const opacityEl = $('#range-stack-opacity');
  opacityEl.addEventListener('input', () => {
    ui.stack.opacity = Number(opacityEl.value);
    $('#out-stack-opacity').textContent = ui.stack.opacity.toFixed(2);
    for (const p of state.stackPlanes) p.mat.uniforms.uOpacity.value = ui.stack.opacity;
  });

  // volume controls
  const thresholdEl = $('#range-threshold');
  thresholdEl.addEventListener('input', () => {
    setVolumeThreshold(Number(thresholdEl.value));
  });

  const stepsEl = $('#range-steps');
  stepsEl.addEventListener('input', () => {
    ui.volumeMode.steps = Number(stepsEl.value);
    $('#out-steps').textContent = String(ui.volumeMode.steps);
    if (state.volumeMat) state.volumeMat.uniforms.uSteps.value = ui.volumeMode.steps;
  });

  $('#toggle-soft').addEventListener('change', (e) => {
    ui.volumeMode.soft = e.target.checked;
    if (state.volumeMat) state.volumeMat.uniforms.uSoft.value = ui.volumeMode.soft ? 1 : 0;
  });

  const aiToggle = $('#toggle-aimask');
  const aiState = $('#aimask-state');
  if (aiToggle) {
    if (!state.meta.bone_mask) {
      aiToggle.disabled = true;
      if (aiState) aiState.textContent = 'AI 骨掩膜：数据不可用';
    } else {
      aiToggle.addEventListener('change', async (e) => {
        if (!e.target.checked) {
          ui.volumeMode.boneMask = false;
          if (state.volumeMat) state.volumeMat.uniforms.uUseMask.value = 0;
          if (state.boneMaskPrevThreshold !== null) {
            setVolumeThreshold(state.boneMaskPrevThreshold);
            state.boneMaskPrevThreshold = null;
          }
          if (state.boneMaskPrevSoft) {
            ui.volumeMode.soft = true;
            const softEl = $('#toggle-soft');
            if (softEl) softEl.checked = true;
            if (state.volumeMat) state.volumeMat.uniforms.uSoft.value = 1;
          }
          state.boneMaskPrevSoft = null;
          if (aiState) aiState.textContent = 'AI 骨掩膜：未启用';
          return;
        }

        if (!state.boneMaskData) {
          aiToggle.disabled = true;
          if (aiState) aiState.textContent = 'AI 骨掩膜：加载中…';
          try {
            await ensureBoneMask();
            if (!state.volumeMat) throw new Error('volume renderer not ready');
          } catch (err) {
            state.boneMaskError = err;
            e.target.checked = false;
            aiToggle.disabled = false;
            if (aiState) aiState.textContent = 'AI 骨掩膜：加载失败';
            return;
          }
          aiToggle.disabled = false;
        }

        if (ui.volumeMode.boneMask) return;
        state.boneMaskPrevThreshold = ui.volumeMode.threshold;
        state.boneMaskPrevSoft = ui.volumeMode.soft;
        setVolumeThreshold(120);
        ui.volumeMode.boneMask = true;
        if (state.volumeMat) state.volumeMat.uniforms.uUseMask.value = 1;
        // Keep the first look bone-only; the soft-tissue ghost can be switched
        // back on manually if it is wanted for orientation.
        if (ui.volumeMode.soft) {
          ui.volumeMode.soft = false;
          const softEl = $('#toggle-soft');
          if (softEl) softEl.checked = false;
          if (state.volumeMat) state.volumeMat.uniforms.uSoft.value = 0;
        }
        if (aiState) aiState.textContent = 'AI 骨掩膜：已启用（仅掩膜内骨骼）';
      });
    }
  }

  // window preset
  $$('#window-seg button').forEach((b) => b.addEventListener('click', () => setWindow(b.dataset.window)));

  $('#btn-reset').addEventListener('click', () => fitView());

  // input / reconstruction comparison window
  $('#btn-compare')?.addEventListener('click', openCompare);
  $('#compare-close')?.addEventListener('click', closeCompare);
  $('#compare-modal')?.addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeCompare();
  });
  $('#compare-range')?.addEventListener('input', (e) => setSlice(Number(e.target.value)));
  $('#btn-upload')?.addEventListener('click', openUpload);
  $('#upload-close')?.addEventListener('click', closeUpload);
  $('#upload-start')?.addEventListener('click', startUpload);
  $('#upload-modal')?.addEventListener('click', (e) => {
    if (e.target === e.currentTarget) closeUpload();
  });
  document.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    if (state.uploadOpen) closeUpload();
    else if (state.compareOpen) closeCompare();
  });

  // slice slider + play
  const sliceSlider = $('#range-slice');
  sliceSlider.min = '0';
  sliceSlider.addEventListener('input', () => setSlice(Number(sliceSlider.value)));

  const playBtn = $('#slice-play');
  playBtn.addEventListener('click', () => {
    ui.playing = !ui.playing;
    playBtn.textContent = ui.playing ? '❚❚' : '▶';
    playBtn.setAttribute('aria-label', ui.playing ? '暂停切片播放' : '自动播放切片');
  });

  // panel collapse
  const panel = $('#panel');
  const collapseBtn = $('#panel-collapse');
  collapseBtn.addEventListener('click', () => {
    panel.classList.toggle('collapsed');
    collapseBtn.textContent = panel.classList.contains('collapsed') ? '+' : '–';
  });
  if (window.innerWidth < 760) {
    panel.classList.add('collapsed');
    collapseBtn.textContent = '+';
  }
}

/* ------------------------------------------------------------------ */
/*  boot + render loop                                                 */
/* ------------------------------------------------------------------ */

function showFatal(title, detail) {
  const loading = $('#loading');
  if (loading) {
    loading.classList.remove('hidden');
    loading.innerHTML =
      '<div class="loading-inner"><div class="loading-kicker">ERROR</div>' +
      '<div class="loading-title">' + title + '</div>' +
      '<div class="loading-status">' + (detail || '') + '</div></div>';
  }
}

let lastT = performance.now();
let fpsFrames = 0;
let fpsT = lastT;
let playAcc = 0;

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min(now - lastT, 100);
  lastT = now;

  if (ui.playing && state.data) {
    playAcc += dt;
    if (playAcc >= 55) {
      playAcc = 0;
      setSlice((ui.slice + 1) % state.nz);
    }
  }

  controls.update();
  renderer.render(scene, camera);

  fpsFrames++;
  if (now - fpsT > 500) {
    const fps = Math.round((fpsFrames * 1000) / (now - fpsT));
    const el = $('#fps');
    if (el) el.textContent = fps + ' FPS';
    fpsFrames = 0;
    fpsT = now;
  }
}

function onResize() {
  const w = window.innerWidth;
  const h = window.innerHeight;
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(h, 1);
  camera.updateProjectionMatrix();
}

async function boot() {
  let meta;
  const params = new URLSearchParams(location.search);
  const caseId = params.get('case');
  if (caseId && /^[A-Za-z0-9_-]{4,40}$/.test(caseId)) {
    state.caseId = caseId;
    state.dataBase = './cases/' + encodeURIComponent(caseId) + '/';
  }
  try {
    const res = await fetch(state.dataBase + 'meta.json', { cache: 'no-store' });
    if (!res.ok) throw new Error('meta.json HTTP ' + res.status);
    meta = await res.json();
  } catch (err) {
    showFatal('无法加载数据', String(err && err.message ? err.message : err));
    return;
  }
  state.meta = meta;

  const [nx, ny, nz] = meta.volume.dims;
  state.nx = nx;
  state.ny = ny;
  state.nz = nz;
  const sliceRange = $('#range-slice');
  if (sliceRange) sliceRange.max = String(nz - 1);
  [state.W, state.H, state.D] = meta.volume.extent_mm;
  [state.huMin, state.huMax] = meta.volume.window_hu;

  state.quadGeom = makeQuadGeometry(state.W, state.D);

  const display = meta.display || {};
  const setText = (id, text) => {
    const el = document.getElementById(id);
    if (el && text !== undefined && text !== null) el.textContent = text;
  };
  setText('brand-kicker', display.kicker);
  setText('chip-slices', nz + ' 层');
  setText('chip-res', meta.native.rows + ' × ' + meta.native.cols);
  if (meta.native.pixel_spacing_mm !== undefined) {
    setText('chip-pixel', Number(meta.native.pixel_spacing_mm).toFixed(4) + ' mm 像素');
  }
  setText('info-source', display.source);
  setText('info-native', display.native);
  setText('info-stack', display.stack);
  setText('panel-note', display.note);
  const download = document.querySelector('.panel-link');
  if (download) download.href = state.dataBase + 'skeleton.glb';
  const home = document.getElementById('case-home');
  if (home) home.hidden = !state.caseId;
  if (meta.skeleton) {
    $('#info-threshold').textContent = String(meta.skeleton.threshold_hu);
    $('#info-tris').textContent =
      meta.skeleton.triangles >= 1000
        ? Math.round(meta.skeleton.triangles / 1000) + 'k'
        : String(meta.skeleton.triangles);
  }

  bindUI();
  onResize();

  updateLoading('正在载入 CT 体积数据');
  const volumePromise = loadVolume(meta)
    .then((data) => {
      state.data = data;
      state.progress.volLoaded = data.length;
      state.progress.volTotal = data.length;
      updateLoading('正在生成三维纹理');
    })
    .catch((err) => {
      state.volumeError = err;
      updateLoading('体积数据加载失败');
    });

  const skeletonPromise = loadSkeleton(meta)
    .then((gltf) => {
      setupSkeleton(gltf);
      state.progress.skLoaded = state.progress.skTotal;
      updateLoading('正在生成骨骼表面');
    })
    .catch((err) => {
      state.skeletonError = err;
      state.progress.skLoaded = state.progress.skTotal;
      updateLoading('骨骼网格加载失败');
    });

  await Promise.all([volumePromise, skeletonPromise]);

  if (!state.data) {
    showFatal('体积数据加载失败', String(state.volumeError && state.volumeError.message ? state.volumeError.message : state.volumeError));
    return;
  }

  initSliceWidget();
  state.ready = true;

  setWindow('bone');
  setSlice(Math.round((state.nz - 1) * 0.82));
  setMode('skeleton');

  updateGlow();
  const loading = $('#loading');
  loading.classList.add('hidden');
  document.body.dataset.ready = '1';

  requestAnimationFrame(animate);
}

window.__APP__ = {
  state,
  ui,
  setMode,
  setSlice,
  setWindow,
  fitView,
  buildStack,
  buildVolumeMesh,
  openCompare,
  closeCompare,
  openUpload,
  closeUpload,
  camera,
  controls,
  renderer,
  scene,
};

boot();
