import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const LIMIT = 0.2;
const COLD = new THREE.Color('#2b7de6'), MID = new THREE.Color('#85858a'), HOT = new THREE.Color('#f4513a');
const VIEWS = { left: [-1, 0, 0.08], right: [1, 0, 0.08], top: [0, -0.01, 1], front: [0, 1, 0.08] };
const $ = id => document.getElementById(id);
const shot = new URLSearchParams(location.search).has('shot');
document.body.classList.toggle('shot', shot);

function unpack(text, Type) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0));
  return new Type(bytes.buffer);
}

function colour(r) {
  const t = Math.min(1, Math.abs(r) / LIMIT);
  return MID.clone().lerp(r >= 0 ? HOT : COLD, t);
}

const data = await (await fetch('brain.json')).json();
const names = Object.fromEntries(data.parcels.map(p => [p.parcel, p]));
const params = new URLSearchParams(location.search);
const state = { model: params.get('model') || 'BERT-base', layer: params.get('layer') || '8', mode: params.get('mode') || 'cortex' };

const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: shot });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
$('stage').append(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color('#101114');
const camera = new THREE.PerspectiveCamera(28, 1, 10, 2000);
camera.up.set(0, 0, 1);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.enablePan = false;
controls.minDistance = 200;
controls.maxDistance = 900;
controls.target.set(0, -18, 12);

scene.add(new THREE.HemisphereLight('#ffffff', '#4a4a55', 1.5));
const key = new THREE.DirectionalLight('#ffffff', 2.1);
key.position.set(-0.5, 0.4, 1);
camera.add(key);
scene.add(camera);

function geometry(mesh) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(unpack(mesh.xyz, Int16Array), v => v / 100), 3));
  g.setIndex(new THREE.BufferAttribute(unpack(mesh.faces, Uint16Array), 1));
  g.computeVertexNormals();
  return g;
}

const cortex = ['left', 'right'].map(side => {
  const raw = data.cortex[side], g = geometry(raw);
  g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(g.attributes.position.count * 3), 3));
  const mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.62 }));
  mesh.userData = { parcel: unpack(raw.parcel, Uint8Array), sulc: unpack(raw.sulc, Int8Array) };
  scene.add(mesh);
  return mesh;
});
const deep = data.deep.map(raw => {
  const mesh = new THREE.Mesh(geometry(raw), new THREE.MeshStandardMaterial({ roughness: 0.55 }));
  mesh.userData.id = raw.parcel;
  scene.add(mesh);
  return mesh;
});

const score = id => data.models[state.model][state.layer][id - 1];

function paint() {
  const glass = state.mode === 'deep';
  const table = [MID, ...data.parcels.map(p => colour(score(p.parcel)))];
  for (const mesh of cortex) {
    const { parcel, sulc } = mesh.userData, c = mesh.geometry.attributes.color;
    for (let i = 0; i < parcel.length; i++) {
      const shade = 1 - 0.32 * Math.max(-0.3, Math.min(1, sulc[i] / 50));
      const base = glass ? MID : table[parcel[i]];
      c.setXYZ(i, base.r * shade, base.g * shade, base.b * shade);
    }
    c.needsUpdate = true;
    Object.assign(mesh.material, { transparent: glass, opacity: glass ? 0.13 : 1, depthWrite: !glass });
    mesh.material.needsUpdate = true;
  }
  for (const mesh of deep) {
    const r = score(mesh.userData.id);
    mesh.visible = glass && Math.abs(r) >= 0.05;
    mesh.material.color.copy(colour(r));
  }
}

function sync() {
  const layers = Object.keys(data.models[state.model]);
  if (!layers.includes(state.layer))
    state.layer = layers.reduce((a, b) => Math.abs(b - state.layer) < Math.abs(a - state.layer) ? b : a);
  $('model').value = state.model;
  $('layers').replaceChildren(...layers.map(l => {
    const b = document.createElement('button');
    b.textContent = l;
    b.setAttribute('aria-pressed', l === state.layer);
    b.onclick = () => { state.layer = l; sync(); };
    return b;
  }));
  for (const b of $('mode').children) b.setAttribute('aria-pressed', b.dataset.v === state.mode);
  const all = data.parcels.map(p => [p, score(p.parcel)]);
  const ranked = all.filter(([p]) => p.tissue !== 'ventricle').sort((a, b) => b[1] - a[1]).slice(0, 8);
  $('ranking').replaceChildren(...ranked.map(([p, r]) => {
    const row = document.createElement('tr');
    row.append(...[p.name.replace(/\s*\(.*?\)/g, ''), r.toFixed(3)].map(t => Object.assign(document.createElement('td'), { textContent: t })));
    if (p.tissue === 'white matter')
      row.firstChild.append(Object.assign(document.createElement('small'), { textContent: 'White matter' }));
    return row;
  }));
  $('ranking-title').textContent = `Top regions, ${state.model} layer ${state.layer}`;
  $('mean').textContent = `Mean over all 189 regions: ${(all.reduce((s, x) => s + x[1], 0) / all.length).toFixed(3)}` +
    (state.mode === 'deep' ? '. Showing regions with |r| of 0.05 or more.' : '');
  paint();
}

const reach = () => camera.aspect < 1 ? 700 : 430;
function look(view, distance = reach()) {
  const d = Array.isArray(view) ? view : VIEWS[view];
  camera.position.copy(controls.target).addScaledVector(new THREE.Vector3(...d).normalize(), distance);
  controls.update();
}

const ray = new THREE.Raycaster();
renderer.domElement.addEventListener('pointermove', e => {
  if (e.buttons) { $('tip').hidden = true; return; }
  ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), camera);
  const hit = ray.intersectObjects(state.mode === 'deep' ? deep.filter(m => m.visible) : cortex)[0];
  const id = hit && (hit.object.userData.id ?? hit.object.userData.parcel[hit.face.a]);
  $('tip').hidden = !id;
  if (!id) return;
  const strong = document.createElement('strong');
  strong.textContent = `r = ${score(id).toFixed(3)}`;
  $('tip').replaceChildren(names[id].name, strong);
  $('tip').style.left = `${Math.min(e.clientX + 14, innerWidth - 270)}px`;
  $('tip').style.top = `${Math.min(e.clientY + 14, innerHeight - 80)}px`;
});
renderer.domElement.addEventListener('pointerleave', () => { $('tip').hidden = true; });

$('model').append(...Object.keys(data.models).map(m => new Option(m, m)));
$('model').onchange = e => { state.model = e.target.value; sync(); };
for (const b of $('mode').children) b.onclick = () => { state.mode = b.dataset.v; sync(); };
for (const b of $('views').children) b.onclick = () => look(b.dataset.v);

function resize() {
  renderer.setSize(innerWidth, innerHeight);
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();
look([-1, 0.35, 0.3]);
sync();
renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });

// Used by scripts/render_views.mjs to draw the README figures from this same scene.
window.brainViewer = {
  show(next, view, distance) { Object.assign(state, next); sync(); look(view, distance); controls.update(); renderer.render(scene, camera); },
};
