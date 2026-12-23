import {test,expect} from '@playwright/test';
import {walk,bounds} from '../src/navigation.js';
import {map,shoreline,walkLimits} from '../src/geography.js';
test('mapped river and movement bounds',()=>{
 for(let z=bounds.minZ;z<=bounds.maxZ;z++){const [w,e]=shoreline(z);expect(e-w).toBeGreaterThan(300);const {minX,maxX}=walkLimits(z);expect(minX).toBeLessThan(maxX);expect(w-maxX).toBe(2)}
 expect(walk({x:walkLimits(0).maxX,z:0},-Math.PI/2,1,0,.05).x).toBe(walkLimits(0).maxX);
 let p=walk({x:8,z:0},0,1,1,.05);expect(Math.hypot(p.x-8,p.z)).toBeCloseTo(.105);
 expect(map.west.some(b=>b.id==='178407318')).toBeTruthy();expect(map.east.filter(b=>['10691100','165792123','376075961','40778038'].includes(b.id))).toHaveLength(4);
});
test('real WebGL scene loads and camera can move and face both shores',async({page})=>{
 const errors=[];page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});await page.setViewportSize({width:1024,height:576});await page.goto('/?capture=1');
 await expect(page.locator('canvas')).toBeVisible();await expect(page.locator('#status')).toContainText('Walkable',{timeout:60000});
 await page.screenshot({path:'test-results/pudong.png'});await page.getByRole('button',{name:'Look toward the Bund'}).click();
 const yaw=await page.evaluate(()=>window.__bund.camera.rotation.y);expect(yaw).toBeGreaterThan(0);await page.evaluate(()=>window.__bund.step());
 await page.screenshot({path:'test-results/bund.png'});await page.keyboard.down('KeyA');await page.evaluate(()=>window.__bund.step());await page.keyboard.up('KeyA');
 expect(await page.evaluate(()=>Math.abs(window.__bund.camera.position.z))).toBeGreaterThan(.01);expect(errors).toEqual([]);
});
test('fixed reference cameras preserve photographic viewport without moving player',async({page})=>{
 for(const [name,width,height] of [['pudong',960,427],['bund',960,640]]){
  await page.setViewportSize({width,height});await page.goto('/?reference='+name);
  await expect(page.locator('canvas')).toBeVisible();await page.waitForFunction(()=>window.__bund);
  await page.evaluate(()=>window.__bund.step());
  await page.screenshot({path:'test-results/reference-'+name+'.png'});
  expect(await page.evaluate(()=>window.__bund.camera.position.z)).toBeCloseTo(name==='pudong'?-198.8:264.7,0);
 }
});
test('experimental photo projection compiles on real geometry',async({page})=>{
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 for(const [name,width,height] of [['pudong',960,427],['bund',960,640]]){
  await page.setViewportSize({width,height});await page.goto('/?reference='+name+'&photo=1');
  await page.waitForFunction(()=>window.__bund?.photoEnabled());await page.evaluate(()=>window.__bund.step());
  await page.screenshot({path:'test-results/projected-'+name+'.png'});
 }
 expect(errors).toEqual([]);
});
test('height sources prioritize published values, then OSM tags and independent raster estimates',async()=>{
 const {resolvedHeight}=await import('../src/heights.js');
 const get=id=>[...map.west,...map.east].find(b=>b.id===id);
 expect(resolvedHeight(get('520990197')).height).toBe(252);
 expect(resolvedHeight(get('165792123')).height).toBe(632);
 expect(resolvedHeight(get('40779113')).source).toBe('CNBH-10m estimate');
 expect(resolvedHeight(get('40779113')).height).toBeGreaterThan(12);
});
test('adaptive quality and reflection policies are bounded',async()=>{
 const {adaptiveScale,reflectionDue}=await import('../src/quality.js');
 expect(adaptiveScale(1.0,1.6,20)).toBeCloseTo(.83);
 expect(adaptiveScale(.75,1.6,5)).toBe(.75);
 expect(adaptiveScale(.75,1,60)).toBeCloseTo(.83);
 expect(reflectionDue({framesSince:1,positionDelta:.01,angularDelta:.01,quality:'low'})).toBe(false);
 expect(reflectionDue({framesSince:3,positionDelta:0,angularDelta:0,quality:'low'})).toBe(true);
 expect(reflectionDue({framesSince:0,positionDelta:1,angularDelta:0,quality:'low'})).toBe(true);
});
test('night lighting renders both shores without daytime photo contamination',async({page})=>{
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.setViewportSize({width:1024,height:576});await page.goto('/?capture=1&weather=night&photo=1');
 await expect(page.locator('#status')).toContainText('night study',{timeout:65000});
 expect(await page.evaluate(()=>window.__bund.photoEnabled())).toBe(false);
 await page.screenshot({path:'test-results/night-pudong.png'});
 await page.getByRole('button',{name:'Look toward the Bund'}).click();
 await page.evaluate(()=>window.__bund.step());
 await page.screenshot({path:'test-results/night-bund.png'});
 expect(errors).toEqual([]);
});
test('full-quality night bloom produces a real WebGL reference render',async({page})=>{
 test.slow();
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.setViewportSize({width:960,height:427});await page.goto('/?reference=pudong&weather=night&quality=high');
 await expect(page.locator('#status')).toContainText('night study',{timeout:90000});
 await page.screenshot({path:'test-results/night-bloom-pudong.png'});
 await page.setViewportSize({width:960,height:640});await page.goto('/?reference=bund&weather=night&quality=high');
 await expect(page.locator('#status')).toContainText('night study',{timeout:90000});
 await page.screenshot({path:'test-results/night-bloom-bund.png'});
 expect(errors).toEqual([]);
});
test('scenic viewpoints remain inside the mapped walking corridor with synthetic visitor groups',async({page})=>{
 await page.goto('/?capture=1');await expect(page.locator('#status')).toContainText('Walkable',{timeout:90000});
 expect(await page.evaluate(()=>window.__bund.visitorCount())).toBeGreaterThan(10);
 for(const [label,z] of [['North skyline viewpoint',-185],['South Bund viewpoint',190]]){
  await page.getByRole('button',{name:label}).click();await page.evaluate(()=>window.__bund.step());
  const p=await page.evaluate(()=>({x:window.__bund.camera.position.x,z:window.__bund.camera.position.z}));
  expect(p.z).toBeCloseTo(z);const limits=walkLimits(p.z);expect(p.x).toBeGreaterThan(limits.minX);expect(p.x).toBeLessThan(limits.maxX);
 }
});
