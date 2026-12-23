import loadMujoco from 'mujoco';

const DEG = 180 / Math.PI;
const clamp = (n, a, b) => Math.min(Math.max(n, a), b);

async function inflate(encoded) {
  const bytes = Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

// Add fixtures without modifying the source MJCF, its collision exclusions or its drives.
function sceneXML(robot, lift) {
  const doc = new DOMParser().parseFromString(robot, 'application/xml');
  const world = doc.querySelector('worldbody');
  const add = (parent, tag, options) => {
    const child = doc.createElement(tag);
    for (const [name, value] of Object.entries(options)) child.setAttribute(name, value);
    parent.appendChild(child);
    return child;
  };
  add(world, 'geom', {name: 'floor', type: 'plane', pos: '0 0 -.061', size: '0 0 .05'});
  add(world, 'geom', {name: 'plinth', type: 'box', pos: '0 0 -.032', size: '.26 .34 .028'});
  if (lift) {
    add(world, 'geom', {name: 'board', type: 'box', pos: '.60 .60 .768', size: '.057 .057 .018'});
    add(world, 'geom', {name: 'post', type: 'box', pos: '.60 .60 .345', size: '.042 .042 .405'});
    add(world, 'geom', {name: 'foot', type: 'box', pos: '.60 .60 -.049', size: '.116 .116 .011'});
    const body = add(world, 'body', {name: 'payload', pos: '.582 .591 .806', euler: '0 0 .47'});
    add(body, 'inertial', {pos: '0 0 0', mass: '.035', diaginertia: '.00000933 .00000933 .00000933'});
    add(body, 'freejoint', {name: 'free_cube'});
    add(body, 'geom', {name: 'cube', type: 'box', size: '.02 .02 .02', friction: '1.6 .01 .001',
      condim: 4, solref: '.004 1'});
    const key = doc.querySelector('key[name=home]');
    key.setAttribute('qpos', key.getAttribute('qpos') + ' .582 .591 .806 .97251434 0 0 .23284299');
  }
  return new XMLSerializer().serializeToString(doc);
}

async function createEngine() {
  const tag = document.getElementById('payload');
  const payload = JSON.parse(tag.textContent);
  tag.remove();
  const [mj, files] = await Promise.all([
    inflate(payload.wasm).then(wasmBinary => loadMujoco({wasmBinary, locateFile: file => file})),
    Promise.all(Object.entries(payload.vfs).map(async ([name, data]) => [name, await inflate(data)])),
  ]);
  const vfs = new mj.MjVFS();
  const robot = new TextDecoder().decode(new Map(files).get('robot.xml'));
  const models = new Map();
  for (const [name, data] of files) vfs.addBuffer(name, data);
  for (const lift of [false, true]) {
    const path = lift ? 'lift.xml' : 'arms.xml';
    vfs.addBuffer(path, new TextEncoder().encode(sceneXML(robot, lift)));
  }
  return {
    version: mj.mj_versionString(),
    load(scene) {
      const path = scene === 'lift' ? 'lift.xml' : 'arms.xml';
      if (!models.has(path)) models.set(path, mj.MjModel.from_xml_path(path, vfs));
      return new Simulation(mj, models.get(path), scene);
    },
    dispose() {
      for (const model of models.values()) model.delete();
      vfs.delete();
    },
  };
}

class Simulation {
  constructor(mj, model, scene) {
    this.mj = mj;
    this.scene = scene;
    this.m = model;
    this.d = new mj.MjData(model);
    this.dt = model.opt.timestep;
    const id = (type, name) => mj.mj_name2id(model, mj.mjtObj['mjOBJ_' + type].value, name);
    this.home = id('KEY', 'home');
    this.tcp = ['L', 'R'].map(side => id('SITE', side + '_tcp'));
    this.cube = id('GEOM', 'cube');
    this.fingers = ['L', 'R'].map(side =>
      ['l', 'r'].map(finger => id('GEOM', side + '_4C2_' + finger + '_3')));
    this.drive = Array.from({length: 16}, (_, i) => {
      const side = i < 8 ? 'L' : 'R';
      const name = side + (i % 8 === 7 ? '_4C2_r_1_joint' : '_joint' + (i % 8 + 1));
      const a = id('ACTUATOR', name);
      const j = id('JOINT', name);
      if (a < 0 || j < 0 || model.actuator_trnid[a * 2] !== j) throw Error('关节不匹配 ' + name);
      return {a, q: model.jnt_qposadr[j], min: model.actuator_ctrlrange[2*a],
        max: model.actuator_ctrlrange[2*a+1], speed: i % 8 === 7 ? 1.65 : 1.05};
    });
    if (this.home < 0 || this.tcp.includes(-1) || model.nu !== 16) throw Error('缺少控制接口');
    this.reset();
  }

  reset() {
    this.mj.mj_resetDataKeyframe(this.m, this.d, this.home);
    this.mj.mj_forward(this.m, this.d);
    this.targets = this.drive.map(({a}) => this.d.ctrl[a]);
    this.hold = 0;
    this.complete = false;
    // Reachable markers, 18° and 22° below the two horizontal home positions.
    this.goals = [0, 1].map(side => {
      const [x, y] = this.tip(side);
      const a = (side ? 22 : 18) / DEG;
      return [x * Math.cos(a), y, .81 - x * Math.sin(a)];
    });
  }

  tip(side) {
    const i = this.tcp[side] * 3;
    return this.d.site_xpos.slice(i, i + 3);
  }

  distance(side) {
    return Math.hypot(...this.tip(side).map((v, i) => v - this.goals[side][i]));
  }

  get height() {
    return this.d.geom_xpos[3 * this.cube + 2] - .806;
  }

  grasped() {
    const contacts = this.d.contact;
    const touching = new Set();
    for (let i = 0; i < this.d.ncon; i++) {
      const contact = contacts.get(i);
      if (contact.geom1 === this.cube) touching.add(contact.geom2);
      if (contact.geom2 === this.cube) touching.add(contact.geom1);
      contact.delete();
    }
    contacts.delete();
    return this.fingers.some(pair => pair.every(index => touching.has(index)));
  }

  command(i, radians) {
    this.targets[i] = clamp(radians, this.drive[i].min, this.drive[i].max);
  }

  step() {
    const ctrl = this.d.ctrl;
    for (let i = 0; i < 16; i++) {
      const {a, speed} = this.drive[i];
      const limit = speed * this.dt;
      ctrl[a] += clamp(this.targets[i] - ctrl[a], -limit, limit);
    }
    this.mj.mj_step(this.m, this.d);
    if (this.scene !== 'arms' && !this.complete) {
      const ok = this.scene === 'reach'
        ? this.distance(0) < .025 && this.distance(1) < .025
        : this.height >= .08 && this.grasped();
      this.hold = ok ? this.hold + this.dt : 0;
      this.complete = this.hold >= .5;
    }
  }

  dispose() { this.d.delete(); }
}
