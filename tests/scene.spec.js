import {test,expect} from '@playwright/test';
import {walk,bounds} from '../src/navigation.js';
import {map,shoreline,walkLimits} from '../src/geography.js';
test('mapped river and movement bounds',()=>{
 for(let z=bounds.minZ;z<=bounds.maxZ;z++){const [w,e]=shoreline(z);expect(e-w).toBeGreaterThan(300);const {minX,maxX}=walkLimits(z);expect(minX).toBeLessThan(maxX);expect(w-maxX).toBeGreaterThanOrEqual(1.99)}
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
test('actual pedestrian multipolygon and adjacent road geometry form a connected corridor',async()=>{
 const {promenade,promenadeData}=await import('../src/geography.js');
 expect(promenadeData.relation).toBe('2142077');expect(promenadeData.holes.length).toBeGreaterThan(0);
 let widest=0,narrowest=Infinity;
 for(let z=bounds.minZ;z<=bounds.maxZ;z++){
  const p=promenade(z),w=walkLimits(z);
  widest=Math.max(widest,p.east-p.west);narrowest=Math.min(narrowest,w.maxX-w.minX);
  expect(w.minX).toBeLessThan(w.maxX);
  expect(w.maxX).toBeLessThanOrEqual(p.east);
  expect(p.roadWest).toBeLessThan(p.roadEast);expect(p.roadEast).toBeLessThan(p.west);
  if(z>-200){const prev=walkLimits(z-1);expect(Math.min(prev.maxX,w.maxX)).toBeGreaterThan(Math.max(prev.minX,w.minX));}
 }
 expect(widest).toBeGreaterThan(40);expect(narrowest).toBeGreaterThan(10);
});
test('walking along a corridor narrowing never teleports laterally',()=>{
 for(let z=bounds.minZ+1;z<bounds.maxZ-1;z+=.5){
  const {minX}=walkLimits(z),start={x:minX+.05,z};
  const p=walk(start,Math.PI,1,0,.05,false);
  expect(Math.hypot(p.x-start.x,p.z-start.z)).toBeLessThanOrEqual(.106);
  const b=walkLimits(p.z);expect(p.x).toBeGreaterThanOrEqual(b.minX-1e-3);expect(p.x).toBeLessThanOrEqual(b.maxX+1e-3);
 }
});

test('additional Overture context stays outside river and preserves mapped route',async()=>{
 const {default:data}=await import('../data/overture-context.json',{with:{type:'json'}});
 expect(data.context).toHaveLength(535);
 for(const b of data.context){
  expect(b.source.length).toBeGreaterThan(0);
  for(const [x,z] of b.ring){
   const [west,east]=shoreline(z);
   if(b.bank==='west')expect(x).toBeLessThan(west-1);else expect(x).toBeGreaterThan(east+1);
  }
 }
});

test('periodic multi-directional water normal map is deterministic and normalized',async()=>{
 const {makeWaveNormalData}=await import('../src/waterNormals.js');
 const a=makeWaveNormalData(32),b=makeWaveNormalData(32);
 expect(a).toEqual(b);expect(a.length).toBe(32*32*4);
 let minX=255,maxX=0,minY=255,maxY=0;
 for(let k=0;k<a.length;k+=4){
  const x=a[k]/127.5-1,y=a[k+1]/127.5-1,z=a[k+2]/127.5-1;
  expect(Math.hypot(x,y,z)).toBeCloseTo(1,2);expect(a[k+3]).toBe(255);
  minX=Math.min(minX,a[k]);maxX=Math.max(maxX,a[k]);minY=Math.min(minY,a[k+1]);maxY=Math.max(maxY,a[k+1]);
 }
 expect(maxX-minX).toBeGreaterThan(15);expect(maxY-minY).toBeGreaterThan(15);
});

test('captured facade is valid sparse geometry tied to the local Bund frame',async()=>{
 const {default:d}=await import('../data/reconstruction/telegraph-capture-surface.json',{with:{type:'json'}});
 const {default:p}=await import('../data/reconstruction/telegraph-capture-points.json',{with:{type:'json'}});
 expect(d.positions.length/3).toBe(3348);
 expect(d.indices.length/3).toBe(5821);
 expect(d.uv.length/2).toBe(d.positions.length/3);
 expect(p.positions.length/3).toBe(4583);
 expect(p.colors.length).toBe(p.positions.length);
 expect(d.indices.every(i=>Number.isInteger(i)&&i>=0&&i<d.positions.length/3)).toBeTruthy();
 expect(d.positions.every(Number.isFinite)).toBeTruthy();
 for(let i=0;i<d.positions.length;i+=3){
  expect(d.positions[i]).toBeGreaterThan(-30);expect(d.positions[i]).toBeLessThan(10);
  expect(d.positions[i+1]).toBeGreaterThan(0);expect(d.positions[i+1]).toBeLessThan(25);
  expect(d.positions[i+2]).toBeGreaterThan(270);expect(d.positions[i+2]).toBeLessThan(306);
 }
});

test('regularized facade records measured support and packed geometry arrays',async()=>{
 const {default:g}=await import('../data/reconstruction/telegraph-capture-relief.json',{with:{type:'json'}});
 const n=g.nx*g.ny;
 expect(n).toBe(g.stats.vertices);
 expect(2*(g.nx-1)*(g.ny-1)).toBe(g.stats.triangles);
 expect(Buffer.from(g.depthMillimetersLE,'base64').length).toBe(n*2);
 expect(Buffer.from(g.uv16LE,'base64').length).toBe(n*4);
 expect(Buffer.from(g.confidence8,'base64').length).toBe(n);
 expect(g.stats.confidence_over_0_3_fraction).toBeCloseTo(.731,3);
});

 test('southern extension contains the captured-facade inspection position',()=>{
 const w=walkLimits(275),x=shoreline(275)[0]-9;
 expect(bounds.maxZ-bounds.minZ).toBe(490);expect(x).toBeGreaterThan(w.minX);expect(x).toBeLessThan(w.maxX);
 });

test('plaza mode reaches the photographic sidewalk point without stepping through mapped islands',async()=>{
 const {plazaContains,plazaIntervals}=await import('../src/geography.js');
 const {walkPlaza}=await import('../src/navigation.js');
 let p={x:19.8,z:275};expect(plazaContains(p.x,p.z)).toBeTruthy();
 const before={...p};
 for(let i=0;i<800;i++){p=walkPlaza(p,-Math.PI/2,1,0,.05);expect(plazaContains(p.x,p.z)).toBeTruthy();}
 const interval=plazaIntervals(275)[0];expect(p.x).toBeGreaterThan(before.x+30);
 expect(p.x).toBeLessThanOrEqual(interval[1]);expect(p.x).toBeLessThan(plazaIntervals(275)[1][0]);
});

test('photo-informed terrace platforms remain confined to mapped inner rings',async()=>{
 const {default:data}=await import('../data/terrace-study.json',{with:{type:'json'}});
 const {promenadeData}=await import('../src/geography.js');
 const inside=(p,ring)=>{
  let yes=false;for(let i=0;i<ring.length;i++){
   const [x,z]=ring[i],[a,b]=ring[(i+1)%ring.length];
   const dx=a-x,dz=b-z,t=Math.max(0,Math.min(1,((p[0]-x)*dx+(p[1]-z)*dz)/(dx*dx+dz*dz)));
   if(Math.hypot(p[0]-x-t*dx,p[1]-z-t*dz)<.01)return true;
   if((z>p[1])!==(b>p[1])&&p[0]<(a-x)*(p[1]-z)/(b-z)+x)yes=!yes;
  }return yes;
 };
 for(const t of data.terraces){const h=promenadeData.holes.find(r=>r.id===t.id);expect(h).toBeTruthy();
  for(const step of t.steps){expect(step.height).toBeLessThan(1);for(const p of step.ring)expect(inside(p,h.ring)).toBeTruthy();}
 }
});
