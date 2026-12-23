const $ = s => document.querySelector(s);
const all = s => [...document.querySelectorAll(s)];
const grip = $('#grip');
let sim, viewport, engine, paused = false, side = 0, joint = 0;
let lastTime, remainder = 0, update = 0, inMotion = false;

const rows = Array.from({length:7}, (_, j) => {
  const row = document.createElement('div');
  row.className = 'joint';
  row.innerHTML = `<button title="选择关节 ${j+1}">J${j+1}</button>
    <input id="j${j+1}" aria-label="J${j+1} 目标角度" type="range" step="0.1">
    <output for="j${j+1}">—</output>`;
  $('#joints').append(row);
  const [button, input, output] = row.children;
  button.onclick = () => select(side, j);
  input.onpointerdown = () => select(side, j);
  input.oninput = () => {
    joint = j;
    sim.command(side*8+j, Number(input.value)/DEG);
    syncTargets();
  };
  return {row, input, output};
});

function bar(input, n, min=0, max=100) {
  input.min = min;
  input.max = max;
  input.value = n;
  input.style.setProperty('--percent', (n-min)/(max-min)*100 + '%');
}

function syncTargets() {
  rows.forEach(({row,input}, j) => {
    const i = side*8 + j, ref = sim.drive[i];
    row.classList.toggle('active', j === joint);
    const n = sim.targets[i]*DEG;
    bar(input, n, Math.ceil(ref.min*DEG*10)/10, Math.floor(ref.max*DEG*10)/10);
    input.title = `目标 ${n.toFixed(1)}°`;
  });
  bar(grip, 100 * sim.targets[side*8+7]/sim.drive[side*8+7].max);
}

function readouts() {
  const qpos = sim.d.qpos;
  rows.forEach(({output}, j) => {
    const angle = qpos[sim.drive[side*8+j].q]*DEG;
    output.textContent = (Math.abs(angle)<.05 ? 0 : angle).toFixed(1) + '°';
  });
  const finger = sim.drive[side*8+7];
  const actual = clamp(Math.round(qpos[finger.q]/finger.max*100),0,100);
  $('#gripValue').textContent = `目标 ${grip.value}% · 实测 ${actual}%`;
  $('#clock').textContent = sim.d.time.toFixed(2) + ' s';
  $('#score').classList.toggle('ok',sim.complete);
  const result = sim.complete ? '　已达标' : '';
  if (sim.scene === 'reach') {
    $('#score').textContent = `L ${Math.round(sim.distance(0)*1000)} mm · R ${Math.round(sim.distance(1)*1000)} mm${result}`;
  } else if (sim.scene === 'lift') {
    $('#score').textContent = `抬升 ${Math.round(sim.height*1000)} / 80 mm${result}`;
  } else {
    $('#score').textContent = '14 个臂关节 · 2 个夹爪';
  }
}

function select(arm, j) {
  side = arm;
  joint = j;
  all('[data-side]').forEach((b,i)=>b.setAttribute('aria-pressed',i===arm));
  syncTargets();
  readouts();
}

function commandGrip(value) {
  const i = side*8+7;
  sim.command(i, value/100 * sim.drive[i].max);
  syncTargets();
  readouts();
}

function setPaused(value) {
  paused = value;
  $('#state').textContent = paused ? '已暂停' : '运行中';
  $('#pause').textContent = paused ? '继续仿真' : '暂停仿真';
  document.body.classList.toggle('paused',paused);
  lastTime = undefined;
  readouts();
}

function scene(name) {
  const previous = sim;
  sim = engine.load(name);
  previous?.dispose();
  viewport.load(sim);
  all('nav [data-scene]').forEach(b=>b.setAttribute('aria-pressed', b.dataset.scene===name));
  $('#detail').hidden = name!=='lift';
  $('#objective').textContent = {arms:'CoArm7', reach:'Reach', lift:'Cube Lift'}[name];
  select(0,0);
  remainder = 0;
  setPaused(false);
  viewport.draw(sim,true);
  document.body.dataset.scene = name;
}

function fail(error) {
  const message = $('#loading');
  message.hidden = false;
  message.textContent = '无法运行仿真。请使用支持 WebGL 2、WebAssembly 的新版浏览器。' +
    String(error).slice(0,160);
  console.error(error);
}

function animate(now) {
  try {
    const elapsed = Math.min(80, Math.max(0, now - (lastTime ?? now))) / 1000;
    lastTime = now;
    let moved = false;
    if (!paused && !document.hidden) {
      remainder += elapsed;
      while (remainder >= sim.dt) {
        sim.step();
        remainder -= sim.dt;
      }
      // Idle poses still integrate in MuJoCo. Skip redundant WebGL work.
      const active = sim.d.qvel.some(v=>Math.abs(v)>1e-5);
      moved = active || inMotion;
      inMotion = active;
    }
    if (now-update >= 90) {
      readouts();
      update = now;
    }
    viewport.draw(sim,moved);
    requestAnimationFrame(animate);
  } catch (error) { fail(error); }
}

$('#help').onclick = () => $('#instructions').showModal();
$('#license').onclick = () => $('#notices').showModal();
all('.dismiss').forEach(b=>b.onclick = ()=> b.closest('dialog').close());

try {
  viewport = new Viewport($('#canvas'));
  engine = await createEngine();
  $('#engine').textContent = `MuJoCo ${engine.version} · WASM`;
  scene('arms');
  $('#metrics').textContent = `${sim.m.njnt} 关节 · ${sim.m.nu} 驱动 · ${sim.dt*1000} ms 步长`;
  $('#loading').hidden = true;
  all('[data-side]').forEach((b,i)=>b.onclick = ()=>select(i,joint));
  all('nav [data-scene]').forEach(b=>b.onclick = ()=> {
    try { scene(b.dataset.scene); } catch(error) { fail(error); }
  });
  $('#pause').onclick = () => setPaused(!paused);
  $('#reset').onclick = () => {
    sim.reset();
    remainder = 0;
    select(side,0);
    viewport.draw(sim,true);
  };
  $('#camera').onclick = () => viewport.focus();
  $('#detail').onclick = () => viewport.focus(true);
  $('#open').onclick = () => commandGrip(0);
  $('#close').onclick = () => commandGrip(100);
  grip.oninput = () => commandGrip(Number(grip.value));
  document.addEventListener('visibilitychange',()=> lastTime = undefined);
  document.addEventListener('keydown', e => {
    if (e.ctrlKey || e.altKey || e.metaKey || $('dialog[open]')) return;
    const key = e.key.toLowerCase();
    if (key === 'arrowleft' || key === 'arrowright') {
      if (e.target === grip) return;
      const i=side*8+joint;
      sim.command(i, sim.targets[i] + (key==='arrowleft' ? -1 : 1) * (e.shiftKey ? .1 : 1)/DEG);
      syncTargets();
    } else if (e.repeat) {
      return;
    } else if (key==='l' || key==='r') select(key==='l' ? 0 : 1,joint);
    else if (/^[1-7]$/.test(key)) select(side,Number(key)-1);
    else if (key==='g') commandGrip(grip.value > 50 ? 0 : 100);
    else if (key==='v') viewport.focus();
    else if (key==='home') $('#reset').click();
    else if (key===' ') setPaused(!paused);
    else return;
    e.preventDefault();
  });
  requestAnimationFrame(animate);
} catch (error) { fail(error); }
