import {assetUrl} from './assets.js';
import * as THREE from 'three';
import {shoreline,promenade,walkLimits} from './geography.js';
import canopyData from '../data/reconstruction/aerial-canopies.json' with {type:'json'};

// Authored approximation, not surveyed street-furniture coordinates.
const mat=(color,roughness=.75,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
let seed=3201;
function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function batch(scene,geo,items,material,shadow=false,partition=true){
 if(!items.length)return;
 if(partition&&items.length>180){
  const buckets=new Map();
  for(const item of items){const id=Math.floor(item[2]/60);if(!buckets.has(id))buckets.set(id,[]);buckets.get(id).push(item);}
  for(const group of buckets.values())batch(scene,geo,group,material,shadow,false);
  return;
 }
 const mesh=new THREE.InstancedMesh(geo,material,items.length),o=new THREE.Object3D();
 items.forEach(([x,y,z,sx,sy,sz,a=0,rx=0,rz=0],i)=>{o.position.set(x,y,z);o.scale.set(sx,sy,sz);o.rotation.set(rx,a,rz);o.updateMatrix();mesh.setMatrixAt(i,o.matrix)});
 mesh.computeBoundingSphere();mesh.castShadow=shadow;mesh.receiveShadow=true;scene.add(mesh);return mesh;
}
export async function buildStreet(scene,night=false,terraces=null,aerialCanopies=true,riverLamps=true,clearTerrace=null){
 const stone=mat(0xb7b8b5),metal=mat(0x3e484a,.55,.55),bark=mat(0xb5b1a8),lamp=mat(0xe0ddc9,.35),mark=mat(0xe5e3d8);
 if(night){lamp.emissive.setHex(0xffd58b);lamp.emissiveIntensity=3;}
 const loader=new THREE.TextureLoader();
 const [leafTexture,barkTexture]=await Promise.all(['tree_leaf_card.webp','tree_bark.webp'].map(p=>loader.loadAsync(assetUrl('materials/'+p))));
 for(const t of [leafTexture,barkTexture])t.colorSpace=THREE.SRGBColorSpace;
 bark.map=barkTexture;
 const foliage=new THREE.MeshStandardMaterial({map:leafTexture,color:0xc4d7a5,roughness:.88,side:THREE.DoubleSide,alphaTest:.44});
 const hedgeMat=foliage.clone();hedgeMat.color.setHex(0x81985f);
 const cube=new THREE.BoxGeometry(1,1,1),cyl=new THREE.CylinderGeometry(1,1,1,10),cone=new THREE.CylinderGeometry(.65,1,1,9),card=new THREE.PlaneGeometry(1,1);
 const bases=[],posts=[],tops=[],caps=[],trunks=[],branches=[],leaves=[],measuredLeaves=[],hedges=[],planters=[],lanes=[],curbs=[];
 function tree(tx,tz,scale=1,base=0){
  const h=(3.3+rand()*1.2)*scale;trunks.push([tx,base+h*.45,tz,.19*scale,h*.9,.19*scale,0,0,.035]);
  for(let i=0;i<10;i++){
   const theta=i*Math.PI/5+rand()*.25,rad=(.9+rand()*.8)*scale,top=h+(rand()*.7-.25)*scale;
   const bx=tx+Math.cos(theta)*rad,bz=tz+Math.sin(theta)*rad;
   branches.push({a:[tx,base+h*.55,tz],b:[bx,base+top,bz],rad:.045*scale});
   for(let j=0;j<14;j++){
    const a=rand()*Math.PI*2,r=rand()*.75*scale,x=tx+Math.cos(theta)*rad+Math.cos(a)*r,z=tz+Math.sin(theta)*rad+Math.sin(a)*r;
    const y=base+top+rand()*1.6*scale,sz=(1.25+rand()*.8)*scale;leaves.push([x,y,z,sz,sz*.92,1,rand()*Math.PI*2,(rand()-.5)*1.4,(rand()-.5)*1.5]);
   }
  }
 }
 // Canopy positions are observed density maxima from the calibrated drone
 // reconstruction. Use them as approximate crown locations; retain PBR
 // procedural trunk/leaf geometry, since the drone does not see undersides.
 const captured=aerialCanopies?canopyData.canopies.map(v=>{
  const p=promenade(v.z),walk=walkLimits(v.z);let x=Math.min(v.x,walk.minX-1.3);
  if(x>p.roadWest&&x<p.roadEast)x=p.roadEast+.8;
  return {...v,x,observedX:v.x,height:Math.min(v.estimatedHeight,12.8)};
 }):[];
 function nearObserved(x,z){return captured.some(v=>Math.hypot(x-v.x,z-v.z)<v.radius+2.1);}
 function measuredTree(v){
  const tx=v.x,tz=v.z,h=v.height,r=v.radius,stem=Math.max(2.2,h*.59),trunkRadius=Math.max(.22,r*.061);
  trunks.push([tx,stem*.48,tz,trunkRadius,stem*.96,trunkRadius,0,0,.012]);
  const lobes=18,leafCount=43;
  for(let i=0;i<lobes;i++){
   const a=i*Math.PI*2/lobes+rand()*.3,b=(.28+rand()*.54)*r,y=h*(.58+rand()*.25),bx=tx+Math.cos(a)*b,bz=tz+Math.sin(a)*b;
   branches.push({a:[tx,stem*(.5+rand()*.26),tz],b:[bx,y,bz],rad:trunkRadius*(.19+rand()*.16)});
   const clumpR=r*(.27+rand()*.12),clumpH=h*(.13+rand()*.10);
   for(let j=0;j<leafCount;j++){
    const phi=rand()*Math.PI*2,rr=Math.sqrt(rand())*clumpR,dx=Math.cos(phi)*rr,dz=Math.sin(phi)*rr,dy=(rand()-.40)*clumpH;
    const cx=bx+dx,cz=bz+dz,cy=Math.min(h-.15,y+dy),size=.68+rand()*.70;
    measuredLeaves.push([cx,cy,cz,size,size*(.85+rand()*.2),1,rand()*6.28,(rand()-.5)*1.5,(rand()-.5)*1.7]);
   }
  }
  // Central and lower canopy tufts: no billboard tree sheet, just shaded leaf cards.
  for(let j=0;j<210;j++){
   const a=rand()*Math.PI*2,rr=Math.sqrt(rand())*r*.75,cy=h*(.55+rand()*.39),size=.7+rand()*.65;
   measuredLeaves.push([tx+Math.cos(a)*rr,cy,tz+Math.sin(a)*rr,size,size*.9,1,rand()*6.28,(rand()-.5)*1.6,(rand()-.5)*1.7]);
  }
 }
 for(const v of captured)measuredTree(v);
 for(let z=-430;z<430;z+=24){
  const w=shoreline(z)[0],p=promenade(z),x=w-1.1;
  if(riverLamps){bases.push([x,.12,z,.52,.24,.52]);posts.push([x,2.05,z,.066,3.9,.066]);tops.push([x,4.2,z,.19,.5,.19]);caps.push([x,4.47,z,.29,.14,.29],[x,3.94,z,.16,.12,.16]);}
  const planterX=(p.west+p.roadEast)/2;if(!clearTerrace?.(planterX,z+5))planters.push([planterX,.26,z+5,1.3,.52,12]);
  for(let q=0;q<48;q++){const pz=z+q*.25,xx=(promenade(pz).west+promenade(pz).roadEast)/2;if(clearTerrace?.(xx,pz))continue;hedges.push([xx+(rand()-.5)*.5,.82,pz,1.15,.72,1,rand()*6.28,rand()*.35,rand()*.5]);}
  const treeX=p.roadWest-1.7-rand()*1.2;if(!nearObserved(treeX,z+8))tree(treeX,z+8);
  // Waterfront park greenery at plausible spots, not mapped individual trees.
  if(z%48===-22||z%48===2){const e=shoreline(z)[1];tree(e+10,z,.8);tree(e+19,z+8,.95);}
 }
 if(terraces){
  for(const p of terraces.trees)if(!nearObserved(p.x,p.z))tree(p.x,p.z,1.05+rand()*.32,p.height);
  for(const p of terraces.planters)planters.push([p.x,p.height+.14,p.z,p.w,.28,2.9]);
  for(const p of terraces.hedges)for(let i=0;i<12;i++){const r=rand();hedges.push([p.x+(r-.5)*p.w,p.height+.5,p.z+(rand()-.5)*2.6,1.2,.9,1,rand()*6.28,rand()-.5,rand()-.5]);}
 }
 for(let z=-440;z<440;z+=6){
  const p=promenade(z),q=promenade(z+6),c=(p.roadWestCenter+p.roadEastCenter)/2,c2=(q.roadWestCenter+q.roadEastCenter)/2;
  const angle=Math.atan2(c2-c,6);
  lanes.push([(c+c2)/2,.003,z+3,.13,.012,2.8,angle]);
  for(const edge of ['roadEast','roadWest']){const x=(p[edge]+q[edge])/2,a=Math.atan2(q[edge]-p[edge],6);curbs.push([x,.04,z+3,.24,.12,6.05,a])}
 }
 batch(scene,cube,bases,stone);batch(scene,cyl,posts,metal);batch(scene,cone,tops,lamp);batch(scene,cyl,caps,metal);
 batch(scene,cone,trunks,bark,true);
 const branchMesh=new THREE.InstancedMesh(cone,bark,branches.length),o=new THREE.Object3D(),up=new THREE.Vector3(0,1,0);
 branches.forEach(({a,b,rad},i)=>{const p=new THREE.Vector3(...a),q=new THREE.Vector3(...b),d=q.clone().sub(p);o.position.copy(p).add(q).multiplyScalar(.5);o.quaternion.setFromUnitVectors(up,d.clone().normalize());o.scale.set(rad,d.length(),rad);o.updateMatrix();branchMesh.setMatrixAt(i,o.matrix)});
 branchMesh.castShadow=true;scene.add(branchMesh);batch(scene,card,leaves,foliage,true);
 const capturedLeafMat=foliage.clone();capturedLeafMat.color.setHex(0x9aa984);
 // Instanced random, restrained leaf tint differences across observed crowns.
 const capturedLeafMesh=batch(scene,card,measuredLeaves,capturedLeafMat,true,false);
 if(capturedLeafMesh){const tint=new THREE.Color();for(let i=0;i<measuredLeaves.length;i++){const v=.72+rand()*.28;tint.setRGB(v,v*(.94+rand()*.08),v*(.83+rand()*.16));capturedLeafMesh.setColorAt(i,tint);}capturedLeafMesh.instanceColor.needsUpdate=true;}
 if(captured.length&&!night){const c=document.createElement('canvas');c.width=c.height=64;const ctx=c.getContext('2d'),g=ctx.createRadialGradient(32,32,1,32,32,32);g.addColorStop(0,'rgba(0,0,0,.25)');g.addColorStop(.48,'rgba(0,0,0,.12)');g.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=g;ctx.fillRect(0,0,64,64);const m=new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(c),transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}),o=new THREE.InstancedMesh(new THREE.PlaneGeometry(1,1),m,captured.length),t=new THREE.Object3D();captured.forEach((v,i)=>{t.position.set(v.x,.025,v.z);t.rotation.x=-Math.PI/2;t.scale.set(v.radius*2.3,v.radius*2.3,1);t.updateMatrix();o.setMatrixAt(i,t.matrix)});o.computeBoundingSphere();scene.add(o);}
 batch(scene,card,hedges,hedgeMat);
 batch(scene,cube,planters,stone);batch(scene,cube,lanes,mark);batch(scene,cube,curbs,stone);
 return {observedCanopies:captured.length,greenSamples:canopyData.greenSamples,captured,leafCards:leaves.length+measuredLeaves.length};
}
