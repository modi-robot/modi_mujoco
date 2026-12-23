import * as THREE from 'three';
import {OrbitControls} from 'orbit';

// MuJoCo stores vertices in each geom's local frame after compiling the meshes.
// Use the compiled triangle order and the original per-face motor cap UVs.
function geometryFor(m, id) {
  const result = new THREE.BufferGeometry();
  const start = m.mesh_faceadr[id] * 3;
  const length = m.mesh_facenum[id] * 3;
  const vertex = m.mesh_vertadr[id] * 3;
  const positions = new Float32Array(length * 3);
  const colors = new Float32Array(length * 3);
  const white = new THREE.Color('#f5f6f6'), black = new THREE.Color('#252a30');
  const faces = m.mesh_face, vertices = m.mesh_vert;
  const texture = m.mesh_texcoord, uvFaces = m.mesh_facetexcoord;
  const uv = m.mesh_texcoordadr[id];
  for (let i=0; i<length; i++) {
    const index = vertex + 3 * faces[start+i];
    positions.set(vertices.subarray(index, index+3), 3*i);
    const cap = uv >= 0 && texture[2*(uv + uvFaces[start+i])] > .5;
    (cap ? black : white).toArray(colors, 3*i);
  }
  result.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  result.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  result.computeVertexNormals();
  return result;
}

class Viewport {
  constructor(canvas) {
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x293644);
    this.scene.fog = new THREE.FogExp2(0x293644, .12);
    this.renderer = new THREE.WebGLRenderer({canvas, alpha: false, antialias: true});
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.6));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    this.camera = new THREE.PerspectiveCamera(34, 1, .008, 32);
    this.camera.up.set(0, 0, 1);
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.minDistance = .16;
    this.orbit.maxDistance = 6;
    this.orbit.maxPolarAngle = Math.PI/2 - .035;
    this.orbit.enableDamping = true;
    this.orbit.dampingFactor = .19;
    this.orbit.addEventListener('change', () => this.dirty = true);
    this.orbit.addEventListener('start', () => this.manual = true);
    const sky = new THREE.HemisphereLight(0xf3f8ff, 0x958a83, 1.63);
    sky.position.set(0, 0, 3);
    const sun = new THREE.DirectionalLight(0xfff5e1, 2.03);
    sun.position.set(2.2, -1.7, 3.4);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024,1024);
    Object.assign(sun.shadow.camera, {left:-1.65, right:1.65, top:1.65, bottom:-1.65, near:1, far:7});
    sun.shadow.normalBias = .001;
    sun.shadow.bias = -.00025;
    const rim = new THREE.DirectionalLight(0xd9ebff, 1.36);
    rim.position.set(-1.3, 2, 1);
    this.scene.add(sun, sky, rim);

    const tile = document.createElement('canvas');
    tile.width = tile.height = 256;
    const ctx = tile.getContext('2d');
    ctx.fillStyle = '#3b4758';
    ctx.fillRect(0, 0, 256, 256);
    ctx.fillStyle = '#5b6777';
    for (const origin of [0, 128]) {
      ctx.fillRect(origin, 0, 1.5, 256);
      ctx.fillRect(0, origin, 256, 1.5);
    }
    const texture = new THREE.CanvasTexture(tile);
    texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
    texture.colorSpace = THREE.SRGBColorSpace;
    texture.repeat.set(125,125);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(50,50),
      new THREE.MeshStandardMaterial({map:texture, roughness:.94}));
    floor.position.z = -.061;
    floor.receiveShadow = true;
    this.scene.add(floor);
    this.shell = new THREE.MeshStandardMaterial({vertexColors:true, roughness:.56, metalness:.08});
    this.geometryCache = new Map();
    this.assembly = new THREE.Group();
    this.scene.add(this.assembly);
    this.labels = [...document.querySelectorAll('.arm-label')];
    this.rotation = new THREE.Matrix4();
    this.p = new THREE.Vector3();
    this.sidebar = document.querySelector('#stage');
    new ResizeObserver(() => this.resize()).observe(this.sidebar);
    this.resize();
  }

  resize() {
    const w = this.sidebar.clientWidth, h = this.sidebar.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
    if (!this.manual) this.focus(this.close);
    this.dirty = true;
  }

  focus(close = false) {
    this.close = close;
    this.manual = false;
    this.orbit.enableDamping = false;
    this.orbit.update();
    const distance = close ? .56 : Math.max(this.lift ? 2.83 : 2.52, 3.32 / this.camera.aspect);
    this.orbit.target.fromArray(close ? [.59, .59, .854] : [.235, .0, this.lift ? .37 : .45]);
    this.camera.position.fromArray(close ? [1, -.18, .52] : [1, .27, .56])
      .setLength(distance).add(this.orbit.target);
    this.orbit.update();
    this.orbit.enableDamping = true;
    this.dirty = true;
  }

  load(sim) {
    this.lift = sim.scene === 'lift';
    for (const o of this.assembly.children) {
      if (o.material === this.shell) continue;
      o.geometry.dispose();
      o.material.dispose();
    }
    this.assembly.clear();
    this.meshes = [];
    const m = sim.m;
    for (let i=0; i<m.ngeom; i++) {
      const name = sim.mj.mj_id2name(m, sim.mj.mjtObj.mjOBJ_GEOM.value, i);
      if (name === 'floor') continue;
      let mesh;
      if (m.geom_type[i] === sim.mj.mjtGeom.mjGEOM_MESH.value) {
        const id = m.geom_dataid[i];
        if (!this.geometryCache.has(name)) this.geometryCache.set(name, geometryFor(m, id));
        mesh = new THREE.Mesh(this.geometryCache.get(name), this.shell);
      } else {
        const size = Array.from(m.geom_size.slice(3*i, 3*i+3), x => 2*x);
        const color = {post:0xe0e6ec, foot:0xc4cdd7, cube:0xff752b}[name] ?? 0xbc936d;
        mesh = new THREE.Mesh(new THREE.BoxGeometry(...size),
          new THREE.MeshStandardMaterial({color, roughness:.68}));
      }
      mesh.receiveShadow = mesh.castShadow = true;
      this.assembly.add(mesh);
      this.meshes.push({mesh, i});
    }
    this.lines = [];
    if (sim.scene === 'reach') sim.goals.forEach((goal, side) => {
      const color = side ? 0xffad72 : 0x57eed7;
      const target = new THREE.Mesh(new THREE.SphereGeometry(.025,24,16),
        new THREE.MeshBasicMaterial({color, transparent:true, opacity:.75}));
      target.position.fromArray(goal);
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3().fromArray(goal), new THREE.Vector3(),
      ]), new THREE.LineDashedMaterial({color, dashSize:.013, gapSize:.008}));
      line.frustumCulled = false;
      this.assembly.add(target, line);
      this.lines.push(line);
    });
    this.focus(false);
  }

  draw(sim, moved) {
    this.orbit.update();
    if (!this.dirty && !moved) return;
    const positions = sim.d.geom_xpos, matrices = sim.d.geom_xmat;
    for (const {mesh, i} of this.meshes) {
      mesh.position.fromArray(positions, 3*i);
      const a = 9*i;
      this.rotation.set(
        matrices[a], matrices[a+1], matrices[a+2], 0,
        matrices[a+3], matrices[a+4], matrices[a+5], 0,
        matrices[a+6], matrices[a+7], matrices[a+8], 0, 0,0,0,1);
      mesh.quaternion.setFromRotationMatrix(this.rotation);
    }
    this.lines.forEach((line, side) => {
      const coords = line.geometry.attributes.position;
      coords.setXYZ(1, ...sim.tip(side));
      coords.needsUpdate = true;
      line.computeLineDistances();
    });
    this.renderer.render(this.scene, this.camera);
    this.labels.forEach((label, side) => {
      this.p.fromArray(sim.tip(side)).project(this.camera);
      label.hidden = this.close || this.p.z > 1 || this.p.z < -1;
      label.style.left = (1 + this.p.x) * 50 + '%';
      label.style.top = (1 - this.p.y) * 50 + '%';
    });
    this.dirty = false;
  }
}
