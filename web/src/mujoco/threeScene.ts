import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { MjData, MjModel } from '@mujoco/mujoco';
import type { MujocoModule } from './runtime';

export interface CameraPreset {
  id: string;
  label: string;
  labelZh: string;
  pos: [number, number, number];
  target: [number, number, number];
  fov?: number;
}

interface SyncedGeom {
  gid: number;
  name: string;
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
  baseColor: THREE.Color;
  isFinger: boolean;
  isKey: boolean;
  keyMidi: number | null;
  isBlackKey: boolean;
}

function makeStudioFloorTexture(): THREE.CanvasTexture {
  const size = 512;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#14171d';
  ctx.fillRect(0, 0, size, size);

  // Subtle architectural tile seams
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
  ctx.lineWidth = 2;
  ctx.strokeRect(1, 1, size - 2, size - 2);
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.018)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(size / 2, 0);
  ctx.lineTo(size / 2, size);
  ctx.moveTo(0, size / 2);
  ctx.lineTo(size, size / 2);
  ctx.stroke();

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(28, 28);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function makeBaodingBallTexture(primary: string, secondary: string, stripe: string): THREE.CanvasTexture {
  const w = 512;
  const h = 256;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, primary);
  grad.addColorStop(0.5, secondary);
  grad.addColorStop(1, primary);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  // Subtle wood grain bands + clear meridional orientation stripes so ball spin is vivid
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
  ctx.lineWidth = 2;
  for (let y = 12; y < h; y += 16) {
    ctx.beginPath();
    for (let x = 0; x <= w; x += 16) {
      const yy = y + Math.sin((x / w) * Math.PI * 4 + y * 0.1) * 3.5;
      if (x === 0) ctx.moveTo(x, yy);
      else ctx.lineTo(x, yy);
    }
    ctx.stroke();
  }

  // Equator brass inlay band + two meridian arcs for clear spin visual feedback
  ctx.fillStyle = stripe;
  ctx.fillRect(0, h / 2 - 5, w, 10);
  ctx.fillRect(w * 0.25 - 4, 0, 8, h);
  ctx.fillRect(w * 0.75 - 4, 0, 8, h);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const NOTE_TO_SEMI: Record<string, number> = {
  C: 0, Cs: 1, D: 2, Ds: 3, E: 4, F: 5, Fs: 6, G: 7, Gs: 8, A: 9, As: 10, B: 11,
};

function parseKeyGeomMidi(geomName: string): { midi: number; isBlack: boolean } | null {
  if (!geomName.startsWith('geom_')) return null;
  const note = geomName.slice(5);
  const m = /^([A-G]s?)(\d)$/.exec(note);
  if (!m) return null;
  const semi = NOTE_TO_SEMI[m[1]];
  if (semi === undefined) return null;
  const oct = parseInt(m[2], 10);
  const midi = (oct + 1) * 12 + semi;
  const isBlack = m[1].endsWith('s');
  return { midi, isBlack };
}

export class MujocoThreeViewport {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;

  private rootGroup = new THREE.Group();
  private syncedGeoms: SyncedGeom[] = [];
  private keyGeomByMidi = new Map<number, SyncedGeom>();
  private pedalGeom: SyncedGeom | null = null;
  private resizeObserver: ResizeObserver;

  private tmpMat4 = new THREE.Matrix4();
  private tmpQuat = new THREE.Quaternion();
  private camLerpActive = false;
  private camGoalPos = new THREE.Vector3();
  private camGoalTarget = new THREE.Vector3();
  private camGoalFov = 42;

  private orbitEnabled = false;
  private orbitCenter = new THREE.Vector3(0.004, 0.064, 0.165);
  private orbitSpeedRadPerSec = (Math.PI * 2) / 90.0; // 90 s per revolution

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      alpha: false,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 1280, container.clientHeight || 720);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.12;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.innerHTML = '';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#0f1218');
    this.scene.fog = new THREE.FogExp2('#0f1218', 0.24);

    // Keep MuJoCo Z-up coordinate convention natively!
    this.camera = new THREE.PerspectiveCamera(
      42,
      (container.clientWidth || 1280) / Math.max(1, container.clientHeight || 720),
      0.01,
      40
    );
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(0.06, -0.92, 0.56);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.minDistance = 0.14;
    this.controls.maxDistance = 4.2;
    this.controls.maxPolarAngle = Math.PI * 0.49;
    this.controls.target.set(0.06, 0.06, 0.05);
    this.controls.addEventListener('start', () => {
      this.camLerpActive = false;
      this.orbitEnabled = false;
    });

    this.setupLighting();
    this.scene.add(this.rootGroup);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private setupLighting(): void {
    const hemi = new THREE.HemisphereLight('#dce6f5', '#20242e', 0.72);
    hemi.position.set(0, 0, 4);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight('#fff6e9', 2.05);
    keyLight.position.set(0.65, -0.95, 1.55);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.2;
    keyLight.shadow.camera.far = 6.0;
    const d = 1.05;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.00035;
    keyLight.shadow.normalBias = 0.008;
    this.scene.add(keyLight);

    const fillLight = new THREE.DirectionalLight('#a8c5eb', 0.78);
    fillLight.position.set(-1.1, 0.45, 1.15);
    this.scene.add(fillLight);

    const rimLight = new THREE.DirectionalLight('#f2d091', 0.45);
    rimLight.position.set(0.1, 1.1, 0.65);
    this.scene.add(rimLight);
  }

  private handleResize(): void {
    const w = this.container.clientWidth || window.innerWidth;
    const h = Math.max(1, this.container.clientHeight || window.innerHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  clearModel(): void {
    for (const item of this.syncedGeoms) {
      item.mesh.geometry.dispose();
      item.material.dispose();
      this.rootGroup.remove(item.mesh);
    }
    this.syncedGeoms = [];
    this.keyGeomByMidi.clear();
    this.pedalGeom = null;
  }

  loadModel(mujoco: MujocoModule, model: MjModel, mode: 'piano' | 'baoding'): void {
    this.clearModel();

    const floorTex = makeStudioFloorTexture();
    const ballATex = mode === 'baoding' ? makeBaodingBallTexture('#d87828', '#b55618', '#f6d186') : null;
    const ballBTex = mode === 'baoding' ? makeBaodingBallTexture('#2c66a8', '#1d4475', '#8bd1f5') : null;

    const geomType = model.geom_type as Int32Array;
    const geomSize = model.geom_size as Float64Array;
    const geomDataId = model.geom_dataid as Int32Array;
    const geomMatId = model.geom_matid as Int32Array;
    const geomGroup = model.geom_group as Int32Array;
    const geomRgba = model.geom_rgba as Float32Array;
    const matRgba = model.mat_rgba as Float32Array;

    const meshVert = model.mesh_vert as Float32Array;
    const meshVertAdr = model.mesh_vertadr as Int32Array;
    const meshVertNum = model.mesh_vertnum as Int32Array;
    const meshFace = model.mesh_face as Int32Array;
    const meshFaceAdr = model.mesh_faceadr as Int32Array;
    const meshFaceNum = model.mesh_facenum as Int32Array;

    const T_PLANE = mujoco.mjtGeom.mjGEOM_PLANE.value;
    const T_SPHERE = mujoco.mjtGeom.mjGEOM_SPHERE.value;
    const T_CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE.value;
    const T_CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER.value;
    const T_BOX = mujoco.mjtGeom.mjGEOM_BOX.value;
    const T_MESH = mujoco.mjtGeom.mjGEOM_MESH.value;
    const OBJ_GEOM = mujoco.mjtObj.mjOBJ_GEOM.value;
    const OBJ_MAT = mujoco.mjtObj.mjOBJ_MATERIAL.value;

    // Update shadow frustum to match scene scale cleanly
    this.scene.traverse((obj) => {
      if (obj instanceof THREE.DirectionalLight && obj.castShadow) {
        const d = mode === 'piano' ? 0.95 : 0.32;
        obj.shadow.camera.left = -d;
        obj.shadow.camera.right = d;
        obj.shadow.camera.top = d;
        obj.shadow.camera.bottom = -d;
        obj.shadow.camera.updateProjectionMatrix();
      }
    });

    for (let g = 0; g < model.ngeom; g++) {
      // Skip collision-only group 3 geoms (e.g. decomposed palm tiles)
      if (geomGroup[g] >= 3) continue;

      const gname = mujoco.mj_id2name(model, OBJ_GEOM, g) || `geom_${g}`;
      const gtype = geomType[g];
      const sx = geomSize[g * 3];
      const sy = geomSize[g * 3 + 1];
      const sz = geomSize[g * 3 + 2];

      let geometry: THREE.BufferGeometry | null = null;
      if (gtype === T_PLANE) {
        const w = sx > 0 ? sx * 2 : 10;
        const h = sy > 0 ? sy * 2 : 10;
        geometry = new THREE.PlaneGeometry(w, h);
      } else if (gtype === T_BOX) {
        geometry = new THREE.BoxGeometry(sx * 2, sy * 2, sz * 2);
      } else if (gtype === T_SPHERE) {
        geometry = new THREE.SphereGeometry(sx, 40, 28);
      } else if (gtype === T_CYLINDER) {
        geometry = new THREE.CylinderGeometry(sx, sx, sy * 2, 24);
        geometry.rotateX(Math.PI / 2);
      } else if (gtype === T_CAPSULE) {
        geometry = new THREE.CapsuleGeometry(sx, sy * 2, 12, 20);
        geometry.rotateX(Math.PI / 2);
      } else if (gtype === T_MESH) {
        const mid = geomDataId[g];
        if (mid < 0) continue;
        const vAdr = meshVertAdr[mid];
        const vNum = meshVertNum[mid];
        const fAdr = meshFaceAdr[mid];
        const fNum = meshFaceNum[mid];
        const positions = new Float32Array(vNum * 3);
        for (let i = 0; i < vNum * 3; i++) {
          positions[i] = meshVert[vAdr * 3 + i];
        }
        const indices = new Uint32Array(fNum * 3);
        for (let i = 0; i < fNum * 3; i++) {
          indices[i] = meshFace[fAdr * 3 + i];
        }
        geometry = new THREE.BufferGeometry();
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));
        geometry.computeVertexNormals();
      }
      if (!geometry) continue;

      const matId = geomMatId[g];
      const matName = matId >= 0 ? mujoco.mj_id2name(model, OBJ_MAT, matId) || '' : '';

      let r = geomRgba[g * 4];
      let gr = geomRgba[g * 4 + 1];
      let b = geomRgba[g * 4 + 2];
      let a = geomRgba[g * 4 + 3];
      if (matId >= 0) {
        r = matRgba[matId * 4];
        gr = matRgba[matId * 4 + 1];
        b = matRgba[matId * 4 + 2];
        a = matRgba[matId * 4 + 3];
      }

      const baseColor = new THREE.Color().setRGB(r, gr, b, THREE.SRGBColorSpace);
      const mat = new THREE.MeshStandardMaterial({
        color: baseColor,
        roughness: 0.48,
        metalness: 0.14,
        transparent: a < 0.99,
        opacity: a,
      });

      if (gname === 'floor') {
        mat.color.set('#ffffff');
        mat.map = floorTex;
        mat.roughness = 0.85;
        mat.metalness = 0.08;
      } else if (matName === 'mat_ebony') {
        mat.color.set('#14151a');
        mat.roughness = 0.24;
        mat.metalness = 0.18;
      } else if (matName === 'mat_white_key') {
        mat.color.set('#f4f1ea');
        mat.roughness = 0.26;
        mat.metalness = 0.04;
      } else if (matName === 'mat_black_key') {
        mat.color.set('#1a1b20');
        mat.roughness = 0.32;
        mat.metalness = 0.12;
      } else if (matName === 'mat_gold') {
        mat.color.set('#d9ab4c');
        mat.roughness = 0.26;
        mat.metalness = 0.84;
      } else if (matName === 'mat_felt') {
        mat.color.set('#8f181c');
        mat.roughness = 0.92;
        mat.metalness = 0.0;
      } else if (matName === 'mat_shell') {
        mat.color.set('#c4cad4');
        mat.roughness = 0.32;
        mat.metalness = 0.56;
      } else if (matName === 'mat_palm') {
        mat.color.set('#313640');
        mat.roughness = 0.46;
        mat.metalness = 0.34;
      } else if (matName === 'mat_silicone') {
        mat.color.set(mode === 'piano' ? '#2c9fd6' : '#3a4656');
        mat.roughness = 0.62;
        mat.metalness = 0.08;
      } else if (matName === 'mat_silicone_left') {
        mat.color.set('#2eb88c');
        mat.roughness = 0.62;
        mat.metalness = 0.08;
      } else if (gname === 'ball_a_geom' && ballATex) {
        mat.color.set('#ffffff');
        mat.map = ballATex;
        mat.roughness = 0.28;
        mat.metalness = 0.06;
      } else if (gname === 'ball_b_geom' && ballBTex) {
        mat.color.set('#ffffff');
        mat.map = ballBTex;
        mat.roughness = 0.28;
        mat.metalness = 0.06;
      }

      const mesh = new THREE.Mesh(geometry, mat);
      mesh.castShadow = gname !== 'floor';
      mesh.receiveShadow = true;
      this.rootGroup.add(mesh);

      const keyParsed = parseKeyGeomMidi(gname);
      const isFinger =
        (gname.includes('finger') || gname.includes('thumb')) &&
        !gname.includes('palm');

      const entry: SyncedGeom = {
        gid: g,
        name: gname,
        mesh,
        material: mat,
        baseColor: mat.color.clone(),
        isFinger,
        isKey: keyParsed !== null,
        keyMidi: keyParsed ? keyParsed.midi : null,
        isBlackKey: keyParsed ? keyParsed.isBlack : false,
      };
      this.syncedGeoms.push(entry);
      if (keyParsed) {
        this.keyGeomByMidi.set(keyParsed.midi, entry);
      }
      if (gname === 'geom_sustain_pedal') {
        this.pedalGeom = entry;
      }
    }
  }

  syncFromData(data: MjData): void {
    const xpos = data.geom_xpos as Float64Array;
    const xmat = data.geom_xmat as Float64Array;
    const m4 = this.tmpMat4;
    const q = this.tmpQuat;

    for (let i = 0; i < this.syncedGeoms.length; i++) {
      const item = this.syncedGeoms[i];
      const g = item.gid;
      const p3 = g * 3;
      const r9 = g * 9;

      item.mesh.position.set(xpos[p3], xpos[p3 + 1], xpos[p3 + 2]);

      // MuJoCo xmat is row-major 3x3
      m4.set(
        xmat[r9], xmat[r9 + 1], xmat[r9 + 2], 0,
        xmat[r9 + 3], xmat[r9 + 4], xmat[r9 + 5], 0,
        xmat[r9 + 6], xmat[r9 + 7], xmat[r9 + 8], 0,
        0, 0, 0, 1
      );
      q.setFromRotationMatrix(m4);
      item.mesh.quaternion.copy(q);
    }
  }

  setKeyHighlight(midi: number, active: boolean): void {
    const item = this.keyGeomByMidi.get(midi);
    if (!item) return;
    if (active) {
      item.material.color.set(item.isBlackKey ? '#e6ad3a' : '#f4c752');
      item.material.emissive.set(item.isBlackKey ? '#9e690b' : '#b87e14');
      item.material.emissiveIntensity = 0.55;
    } else {
      item.material.color.copy(item.baseColor);
      item.material.emissive.set('#000000');
      item.material.emissiveIntensity = 0.0;
    }
  }

  setPedalHighlight(active: boolean): void {
    if (!this.pedalGeom) return;
    this.pedalGeom.material.emissive.set(active ? '#c98c1c' : '#000000');
    this.pedalGeom.material.emissiveIntensity = active ? 0.65 : 0.0;
  }

  setFingerTransparency(transparent: boolean): void {
    for (const item of this.syncedGeoms) {
      if (!item.isFinger) continue;
      item.material.transparent = transparent;
      item.material.opacity = transparent ? 0.34 : 1.0;
      item.material.depthWrite = !transparent;
      item.material.needsUpdate = true;
    }
  }

  setCameraPreset(preset: CameraPreset, instant = false): void {
    this.orbitEnabled = false;
    this.camGoalPos.set(preset.pos[0], preset.pos[1], preset.pos[2]);
    this.camGoalTarget.set(preset.target[0], preset.target[1], preset.target[2]);
    this.camGoalFov = preset.fov ?? 42;
    if (instant) {
      this.camera.position.copy(this.camGoalPos);
      this.controls.target.copy(this.camGoalTarget);
      this.camera.fov = this.camGoalFov;
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.camLerpActive = false;
    } else {
      this.camLerpActive = true;
    }
  }

  setAutoOrbit(enabled: boolean, center?: [number, number, number]): void {
    this.orbitEnabled = enabled;
    if (center) {
      this.orbitCenter.set(center[0], center[1], center[2]);
    }
    if (enabled) {
      this.camLerpActive = false;
    }
  }

  get isAutoOrbit(): boolean {
    return this.orbitEnabled;
  }

  renderFrame(dtSec: number): void {
    if (this.camLerpActive) {
      const k = 1 - Math.exp(-dtSec * 7.5);
      this.camera.position.lerp(this.camGoalPos, k);
      this.controls.target.lerp(this.camGoalTarget, k);
      if (Math.abs(this.camera.fov - this.camGoalFov) > 0.05) {
        this.camera.fov += (this.camGoalFov - this.camera.fov) * k;
        this.camera.updateProjectionMatrix();
      }
      if (
        this.camera.position.distanceTo(this.camGoalPos) < 0.002 &&
        this.controls.target.distanceTo(this.camGoalTarget) < 0.002
      ) {
        this.camLerpActive = false;
      }
    } else if (this.orbitEnabled) {
      const offset = this.camera.position.clone().sub(this.orbitCenter);
      const angle = this.orbitSpeedRadPerSec * dtSec;
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const nx = offset.x * cos - offset.y * sin;
      const ny = offset.x * sin + offset.y * cos;
      offset.x = nx;
      offset.y = ny;
      this.camera.position.copy(this.orbitCenter).add(offset);
      this.controls.target.copy(this.orbitCenter);
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    this.clearModel();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
