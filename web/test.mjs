// Offline browser regression test. Install Playwright in the caller's test workspace.
import assert from 'node:assert/strict';
import {mkdir} from 'node:fs/promises';
import {createRequire} from 'node:module';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

const {chromium} = createRequire(path.resolve('runner.cjs'))('playwright');
const input = path.resolve(process.argv[2] || 'dist/index.html');
const out = path.resolve(process.argv[3] || 'test-results');
await mkdir(out, {recursive:true});
const browser = await chromium.launch({executablePath:process.env.CHROME || undefined,
  args:['--enable-unsafe-swiftshader']});
const size = {width:1280,height:800};
const video = process.env.VIDEO === '1';
const ctx = await browser.newContext({offline:true, viewport:size,
  recordVideo:video ? {dir:out, size} : undefined});
const page = await ctx.newPage();
const problems = [];
page.on('pageerror', e=>problems.push(e.message.slice(0,256)));
page.on('request', request=>{
  if (/^https?:/.test(request.url())) problems.push(request.url());
});
page.on('console', m=>{if(m.type()==='error') problems.push(m.text().slice(0,256));});
const click = selector => page.locator(selector).click();
const press = key => page.keyboard.press(key);
const capture = name => page.screenshot({path:path.join(out,name+'.png'),fullPage:true});
const text = selector => page.locator(selector).textContent();
const waitFor = (callback, arg) => page.waitForFunction(callback,arg,{timeout:30000});
const choose = name => click('nav [data-scene='+name+']');
const angle = degrees => page.locator('#j1').fill(String(degrees));
const passed = () => waitFor(()=>document.querySelector('#score').classList.contains('ok'));
try {
  await page.goto(pathToFileURL(input).href);
  await waitFor(()=>document.body.dataset.scene==='arms');
  assert.match(await text('#metrics'),/26 关节 · 16 驱动/);
  assert.match(await text('#engine'),/MuJoCo 4\.1\.0/);
  await capture('arms');
  await click('#pause');
  const time = await text('#clock');
  await press('r');
  await press('3');
  await press('ArrowRight');
  await press('g');
  await page.waitForTimeout(200);
  assert.equal(await text('#clock'), time);
  assert.equal(await page.locator('#j3').inputValue(),'1');
  assert.equal(await page.locator('#grip').inputValue(),'100');
  await press('Space');
  await waitFor(()=>document.querySelector('#gripValue').textContent.includes('实测 100%'));
  await click('#reset');
  assert.equal(await page.locator('#grip').inputValue(),'0');
  await press('l');
  const before = await page.locator('.arm-label.left').boundingBox();
  await page.mouse.move(430,410);
  await page.mouse.down();
  await page.mouse.move(510,425,{steps:3});
  await page.mouse.up();
  await waitFor(x=>Math.abs(document.querySelector('.arm-label.left').getBoundingClientRect().x-x)>10,before.x);
  await click('#camera');
  await choose('reach');
  await capture('reach');
  await angle(18);
  await click('[data-side="1"]');
  await angle(-22);
  await passed();
  console.log('Reach',await text('#score'));
  await capture('reach-done');
  await choose('lift');
  await capture('lift');
  await click('#detail');
  await waitFor(()=>document.querySelector('.arm-label.left').hidden);
  await capture('detail');
  await click('#close');
  await waitFor(()=>document.querySelector('#gripValue').textContent.includes('实测 42%'));
  await page.waitForTimeout(250);
  await angle(-12);
  await passed();
  console.log('Cube Lift',await text('#score'),await text('#gripValue'));
  await capture('lift-done');
  await click('#open');
  await waitFor(()=>parseInt(document.querySelector('#score').textContent.split(' ')[1]) < 5);
  await press('Home');
  assert.doesNotMatch(await text('#score'),/已达标/);
  await click('#camera');
  await choose('arms');
  await click('#help');
  await click('#instructions .dismiss');
  await click('#license');
  await click('#notices .dismiss');
  if (!video) {
    await page.setViewportSize({width:390,height:844});
    await page.waitForTimeout(300);
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),390);
    await capture('mobile');
  }
  assert.deepEqual(problems, []);
  console.log('OK · Chromium',browser.version(),'· no HTTP requests or JavaScript errors');
} catch(error) {
  console.error(problems,await text('#loading'),await text('#score'),await text('#gripValue'));
  await capture('failure');
  throw error;
} finally {
  await ctx.close();
  await browser.close();
  if (video) console.log('Recording',await page.video().path());
}
