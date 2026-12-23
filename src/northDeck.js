import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {plazaIntervals,promenade,shoreline} from './geography.js';
import data from '../data/north-deck-layout.json' with {type:'json'};
import rail from '../data/north-rail-layout.json' with {type:'json'};
export const deckBounds=Object.freeze({minZ:-317,maxZ:-195});
// 2015 source photographs show seven low risers and broad stone dividers.
// Scale is estimated from adult figures and railing proportions, not a survey.
export const northSteps=Object.freeze({height:1.05,rise:.15,steps:7,tread:.36,firstZ:-316,lastZ:-200,dividers:[-306,-292,-278,-264,-250,-236,-222,-208]});
function intervals(ring,z){const xs=[];for(let i=0;i<ring.length;i++){const [a,b]=ring[i],[c,d]=ring[(i+1)%ring.length];if(Math.min(b,d)<=z&&z<Math.max(b,d))xs.push(a+(c-a)*(z-b)/(d-b));}xs.sort((a,b)=>a-b);const o=[];for(let i=0;i+1<xs.length;i+=2)o.push([xs[i],xs[i+1]]);return o;}
function eastEdge(z){const a=intervals(data.ring,z);return a.length?a.at(-1)[1]:null;}
export function northDeckElevation(x,z,raised=true){if(!raised)return 0;const a=intervals(data.ring,z);if(a.some(([l,h])=>x>=l&&x<=h))return northSteps.height;const e=eastEdge(z),d=e===null?Infinity:x-e;if(z>=northSteps.firstZ&&z<=northSteps.lastZ&&d>=0&&d<northSteps.steps*northSteps.tread)return Math.max(0,northSteps.height-northSteps.rise*Math.floor(d/northSteps.tread));return 0;}
export function northDeckIntervals(z,raised=false){let a=plazaIntervals(z).concat(intervals(data.ring,z).map(([x,y])=>[x+.35,y-.35]));const stairEdge=eastEdge(z);if(raised&&z>=northSteps.firstZ&&z<=northSteps.lastZ&&stairEdge!==null)a.push([stairEdge-.65,stairEdge+northSteps.steps*northSteps.tread+.45]);for(const p of data.planters){if(Math.abs(z-p.z)>p.length/2+.65)continue;const l=p.x-p.width/2-.75,r=p.x+p.width/2+.75,out=[];for(const [x,y] of a){if(r<=x||l>=y)out.push([x,y]);else{if(l>x)out.push([x,l]);if(r<y)out.push([r,y]);}}a=out;}const r=rail.smoothedRail,z0=r[0][1],z1=r.at(-1)[1];if(z>=z0-.55&&z<=z1+.55){let rx=r[0][0];for(let i=1;i<r.length;i++){const p=r[i-1],q=r[i];if(z<=q[1]){rx=THREE.MathUtils.lerp(p[0],q[0],THREE.MathUtils.clamp((z-p[1])/(q[1]-p[1]),0,1));break;}rx=q[0];}const left=rx-.75,right=rx+.75,out=[];for(const [x,y] of a){if(right<=x||left>=y)out.push([x,y]);else{if(left>x)out.push([x,left]);if(right<y)out.push([right,y]);}}a=out;}if(raised&&northSteps.dividers.some(q=>Math.abs(q-z)<.57)){const e=eastEdge(z);if(e!==null){const l=e-.05,h=e+northSteps.steps*northSteps.tread+.2,out=[];for(const [x,y] of a){if(h<=x||l>=y)out.push([x,y]);else{if(l>x)out.push([x,l]);if(h<y)out.push([h,y]);}}a=out;}}return a.filter(([x,y])=>y-x>.4);}
export function northDeckContains(x,z,raised=false){return northDeckIntervals(z,raised).some(([a,b])=>x>=a&&x<=b);}
export function walkNorthDeck(p,yaw,f,s,dt,running=false,raised=false){
 const speed=(running?5:2.1)*Math.max(0,Math.min(dt,.05))/Math.max(1,Math.hypot(f,s)),x=p.x+(-Math.sin(yaw)*f+Math.cos(yaw)*s)*speed,z=THREE.MathUtils.clamp(p.z+(-Math.cos(yaw)*f-Math.sin(yaw)*s)*speed,deckBounds.minZ,deckBounds.maxZ);
 const base=northDeckElevation(p.x,p.z,raised);const valid=(x,z)=>northDeckContains(x,z,raised)&&Math.abs(northDeckElevation(x,z,raised)-base)<=.315;
 if(valid(x,z))return {x,z};let lo=0,hi=1;for(let i=0;i<12;i++){const t=(lo+hi)/2;if(valid(THREE.MathUtils.lerp(p.x,x,t),THREE.MathUtils.lerp(p.z,z,t)))lo=t;else hi=t;}return{x:THREE.MathUtils.lerp(p.x,x,lo),z:THREE.MathUtils.lerp(p.z,z,lo)};
}
export async function buildNorthDeck(scene,paving,raised=false){
 const deckHeight=raised?northSteps.height:data.estimatedDeckHeight,offset=deckHeight-data.estimatedDeckHeight;
 const loader=new THREE.TextureLoader();const [albedo,normal,flowers,leaves]=await Promise.all(['bund-photo-deck.webp','bund-photo-deck-normal.webp','bund-flower-petal-card.webp','tree_leaf_card.webp'].map(n=>loader.loadAsync(assetUrl('materials/'+n))));albedo.colorSpace=flowers.colorSpace=leaves.colorSpace=THREE.SRGBColorSpace;
 for(const tex of [albedo,normal]){tex.wrapS=tex.wrapT=THREE.RepeatWrapping;tex.anisotropy=8;}
 const material=new THREE.MeshStandardMaterial({map:albedo,normalMap:normal,normalScale:new THREE.Vector2(.68,.68),roughness:.82});
 const shape=new THREE.Shape(data.ring.map(([x,z])=>new THREE.Vector2(x,-z))),geo=new THREE.ShapeGeometry(shape),uv=geo.getAttribute('uv'),pos=geo.getAttribute('position');
 for(let i=0;i<pos.count;i++){const x=pos.getX(i),z=-pos.getY(i);uv.setXY(i,(x+.14*z)/data.boardTextureMeters[0],(z-.14*x)/data.boardTextureMeters[1]);}
 const deck=new THREE.Mesh(geo,material);deck.rotation.x=-Math.PI/2;deck.position.y=deckHeight;deck.receiveShadow=true;scene.add(deck);
 const stone=paving.clone();stone.color.setHex(0xcec6b8);const border=new THREE.MeshStandardMaterial({color:0x999991,roughness:.92}),soil=new THREE.MeshStandardMaterial({color:0x435836,roughness:1.});
 const boxGeometry=new THREE.BoxGeometry(1,1,1);
 function box(x,y,z,w,h,d,m,angle=0){const o=new THREE.Mesh(boxGeometry,m);o.position.set(x,y+offset,z);o.scale.set(w,h,d);o.rotation.y=angle;o.receiveShadow=true;o.castShadow=h>.1;scene.add(o);}
 for(const z of data.bandsZ){for(const [a,b] of intervals(data.ring,z)){box((a+b)/2,.036,z,b-a-.12,.018,.68,stone);}}
 let seed=8137;const rand=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);const flowerItems=[],leafItems=[];
 for(const p of data.planters){
  const a=-.14;box(p.x,.18,p.z,p.width,.31,p.length,border,a);box(p.x,.35,p.z,p.width-.48,.14,p.length-.48,soil,a);
  for(let i=0;i<520;i++){const x=(rand()-.5)*(p.width-.65),z=(rand()-.5)*(p.length-.65),w=.17+rand()*.26,y=.43+rand()*.37;const item=[p.x+Math.cos(a)*x+Math.sin(a)*z,y,p.z-Math.sin(a)*x+Math.cos(a)*z,w,rand()*6.28,rand()-.5];(p.red&&rand()>.28?flowerItems:leafItems).push(item);}
 }
 function cards(items,map,color){if(!items.length)return;const m=new THREE.MeshStandardMaterial({map,color,alphaTest:.42,side:THREE.DoubleSide,roughness:.92});const o=new THREE.Object3D(),g=new THREE.InstancedMesh(new THREE.PlaneGeometry(1,1),m,items.length);items.forEach(([x,y,z,w,a,p],i)=>{o.position.set(x,y+offset,z);o.rotation.set(p,a,(rand()-.5)*1);o.scale.set(w,w,1);o.updateMatrix();g.setMatrixAt(i,o.matrix);});g.computeBoundingSphere();g.castShadow=true;g.receiveShadow=true;scene.add(g);}
 cards(flowerItems,flowers,0xffffff);cards(leafItems,leaves,0xa4ac8b);
 if(raised){
  const stepTop=paving.clone();stepTop.color.setHex(0xaaa8a2);stepTop.normalScale.set(.25,.25);
  const stepSide=new THREE.MeshStandardMaterial({color:0x565651,roughness:.9});
  const baseGeo=new THREE.ExtrudeGeometry(shape,{depth:deckHeight-.015,bevelEnabled:false});
  const base=new THREE.Mesh(baseGeo,[stepTop,stepSide]);base.rotation.x=-Math.PI/2;base.receiveShadow=true;scene.add(base);
  const zValues=[northSteps.firstZ,-289.84,-266.96,-253.95,-224.65,-224.14,northSteps.lastZ].sort((a,b)=>a-b);
  // Use all east-ring stations to retain its slight curvature.
  for(const [x,z] of data.ring)if(z>northSteps.firstZ&&z<northSteps.lastZ&&!zValues.includes(z))zValues.push(z);
  zValues.sort((a,b)=>a-b);
  for(let k=1;k<=northSteps.steps;k++){
   const width=(northSteps.steps-k+1)*northSteps.tread,inside=zValues.map(z=>[eastEdge(z),z]),outside=inside.map(([x,z])=>[x+width,z]).reverse();
   const ring=inside.concat(outside),sh=new THREE.Shape(ring.map(([x,z])=>new THREE.Vector2(x,-z)));
   const geo=new THREE.ExtrudeGeometry(sh,{depth:k*northSteps.rise,bevelEnabled:false});
   const uv=geo.attributes.uv;for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)/2,uv.getY(i)/2);
   const o=new THREE.Mesh(geo,[stepTop,stepSide]);o.rotation.x=-Math.PI/2;o.receiveShadow=true;o.castShadow=true;scene.add(o);
  }
  for(const z of northSteps.dividers){const x=eastEdge(z),width=northSteps.steps*northSteps.tread,b=northSteps.height+.23,h=.25,l=.39,v=[x,0,z-l,x+width,0,z-l,x+width,h,z-l,x,b,z-l,x,0,z+l,x+width,0,z+l,x+width,h,z+l,x,b,z+l],ix=[0,2,1,0,3,2,4,5,6,4,6,7,0,4,7,0,7,3,1,2,6,1,6,5,3,7,6,3,6,2];const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(v,3));geo.setIndex(ix);geo.computeVertexNormals();const o=new THREE.Mesh(geo,stepSide);o.castShadow=true;o.receiveShadow=true;scene.add(o);}
 }

 return {planters:data.planters.length,bands:data.bandsZ.length,deckLength:120.53,raised:raised,steps:raised?northSteps.steps:0,stepHeight:raised?northSteps.height:0,dividers:raised?northSteps.dividers.length:0,flowerCards:flowerItems.length+leafItems.length};
}
