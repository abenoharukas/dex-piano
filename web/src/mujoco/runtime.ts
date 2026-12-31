import loadMujoco from '@mujoco/mujoco';
import type { MainModule } from '@mujoco/mujoco';

export type MujocoModule = MainModule;

export interface AssetManifest {
  dex5s_left: string[];
  dex5s_right: string[];
}

export interface SysIdJointEntry {
  name: string;
  fitted: {
    friction: number;
    dynamic_friction: number;
  };
}

export interface SysIdData {
  friction_transition_speed?: number;
  joints: SysIdJointEntry[];
}

let mujocoPromise: Promise<MujocoModule> | null = null;
let manifestPromise: Promise<AssetManifest> | null = null;
let sysidPromise: Promise<SysIdData> | null = null;
const loadedFiles = new Set<string>();
const textCache = new Map<string, string>();

export const VFS_ROOT = '/working';

export async function getMujoco(): Promise<MujocoModule> {
  if (!mujocoPromise) {
    mujocoPromise = loadMujoco();
  }
  return mujocoPromise;
}

export async function getAssetManifest(): Promise<AssetManifest> {
  if (!manifestPromise) {
    manifestPromise = fetch('sim/assets/manifest.json').then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch manifest.json (${r.status})`);
      return r.json();
    });
  }
  return manifestPromise;
}

export async function getSysIdData(): Promise<SysIdData> {
  if (!sysidPromise) {
    sysidPromise = fetch('sim/assets/dex5s_sysid_v2.json').then((r) => {
      if (!r.ok) throw new Error(`Failed to fetch dex5s_sysid_v2.json (${r.status})`);
      return r.json();
    });
  }
  return sysidPromise;
}

export async function fetchTextCached(url: string): Promise<string> {
  const hit = textCache.get(url);
  if (hit !== undefined) return hit;
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch ${url} (${resp.status})`);
  const txt = await resp.text();
  textCache.set(url, txt);
  return txt;
}

function ensureParentDirs(mujoco: MujocoModule, filePath: string): void {
  const parts = filePath.split('/').filter(Boolean);
  let cur = '';
  for (let i = 0; i < parts.length - 1; i++) {
    cur += '/' + parts[i];
    try {
      mujoco.FS.mkdir(cur);
    } catch {
      // Directory already exists
    }
  }
}

export function writeVfsFile(mujoco: MujocoModule, vfsPath: string, data: Uint8Array | string): void {
  ensureParentDirs(mujoco, vfsPath);
  mujoco.FS.writeFile(vfsPath, data);
}

/**
 * Ensures required STL meshes for the requested hand sides are mounted in MuJoCo's Emscripten MEMFS.
 * Files are fetched in parallel batches and cached across mode switches.
 */
export async function ensureMeshesLoaded(
  mujoco: MujocoModule,
  sides: ('dex5s_left' | 'dex5s_right')[],
  onProgress?: (loaded: number, total: number, label: string) => void
): Promise<void> {
  const manifest = await getAssetManifest();
  const relPaths: string[] = [];
  for (const s of sides) {
    for (const p of manifest[s]) {
      const vfsPath = `${VFS_ROOT}/assets/${p}`;
      if (!loadedFiles.has(vfsPath)) {
        relPaths.push(p);
      }
    }
  }
  if (relPaths.length === 0) {
    onProgress?.(1, 1, 'Meshes cached');
    return;
  }

  let done = 0;
  const total = relPaths.length;
  onProgress?.(0, total, `Loading ${total} Unitree Dex5-S meshes...`);

  const concurrency = 8;
  let cursor = 0;
  const worker = async () => {
    while (cursor < relPaths.length) {
      const rel = relPaths[cursor++];
      const url = `sim/assets/${rel}`;
      const vfsPath = `${VFS_ROOT}/assets/${rel}`;
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to fetch mesh ${url} (${resp.status})`);
      }
      const buf = new Uint8Array(await resp.arrayBuffer());
      writeVfsFile(mujoco, vfsPath, buf);
      loadedFiles.add(vfsPath);
      done++;
      onProgress?.(done, total, `Loading Dex5-S meshes (${done}/${total})`);
    }
  };

  await Promise.all(Array.from({ length: Math.min(concurrency, relPaths.length) }, () => worker()));
}
