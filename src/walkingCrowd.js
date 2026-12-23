import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { clone } from 'three/addons/utils/SkeletonUtils.js';
import { assetUrl } from './assets.js';
import { walkLimits } from './geography.js';
import { bounds } from './navigation.js';
const specs=[{key:'casual',height:1.79},{key:'hiker',height:1.70}];
// Synthetic generic visitors, not a reconstruction of real individuals.
// Skeletal animations and deterministic lanes; no identity capture.
export async function createWalkingCrowd(scene,renderer,quality,enabled,heightAt=()=>0){
 if(!enabled)return {count:0,update(){},stats:()=>({count:0,active:0,positions:[],clip:'none'})};
 const compact=!!window.__bundCompact,lod=compact?'lod2':'lod1';
 const manager=new THREE.LoadingManager();
 const ktx=new KTX2Loader(manager).detectSupport(renderer);
 // For the offline portable build the decoder bytes are embedded in the
 // same file. No remote decoder, worker CDN, or network fallback is required.
 if(window.__bundAssets?.['decoder/basis_transcoder.js']){
  manager.setURLModifier(url=>{const n=url.split('/').at(-1);return window.__bundAssets['decoder/'+n]??url;});
  ktx.setTranscoderPath('decoder/');
 }
 ktx.setWorkerLimit(2);
 const loader=new GLTFLoader(manager).setKTX2Loader(ktx).setMeshoptDecoder(MeshoptDecoder);
 const assets=await Promise.all(specs.map(s=>loader.loadAsync(assetUrl('models/walker-'+s.key+'-'+lod+'.glb'))));
 const clips=assets.map(a=>a.animations.find(c=>c.name.toLowerCase().includes('walk')));
 if(clips.some(c=>!c))throw new Error('Walk clip missing from pedestrian asset');
 const agents=[],len=bounds.maxZ-bounds.minZ,count=quality==='low'?22:30;
 let seed=692130;const rand=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);
 for(let i=0;i<count;i++){
  const idx=i%assets.length,root=clone(assets[idx].scene),g=new THREE.Group(),height=specs[idx].height*(.94+rand()*.11),sc=height/specs[idx].height;
  root.scale.setScalar(sc);g.add(root);scene.add(g);root.traverse(o=>{if(o.isMesh){o.receiveShadow=true;o.castShadow=quality!=='low';o.frustumCulled=false;}});
  const mixer=new THREE.AnimationMixer(root),action=mixer.clipAction(clips[idx]);action.play();
  const z=bounds.minZ+(i+.15+rand()*.65)*len/count,dir=i%2?1:-1;
  agents.push({g,root,mixer,phase:rand()*clips[idx].duration,baseZ:z,dir,speed:1.02+rand()*.40,idx,lane:dir>0?.26:.74,x:NaN,z});
 }
 const shadowCanvas=document.createElement('canvas');shadowCanvas.width=shadowCanvas.height=32;const ctx=shadowCanvas.getContext('2d'),r=ctx.createRadialGradient(16,16,1,16,16,16);
 r.addColorStop(0,'rgba(0,0,0,.23)');r.addColorStop(.5,'rgba(0,0,0,.12)');r.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=r;ctx.fillRect(0,0,32,32);
 const shMat=new THREE.MeshBasicMaterial({map:new THREE.CanvasTexture(shadowCanvas),transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1}),shGeo=new THREE.PlaneGeometry(1.1,.75);
 for(const q of agents){const s=new THREE.Mesh(shGeo,shMat);s.rotation.x=-Math.PI/2;s.position.y=.022;scene.add(s);q.shadow=s;}
 let time=0,active=0;
 const wrap=t=>bounds.minZ+((t-bounds.minZ)%len+len)%len;
 function update(camera,dt=0){
  time+=Math.max(0,Math.min(dt,.25));active=0;
  for(const q of agents){
   const z=wrap(q.baseZ+q.dir*q.speed*time),l=walkLimits(z),w=l.maxX-l.minX;
   let x=l.minX+w*q.lane;
   // Give the player space if a pedestrian passes nearby, without moving
   // outside the actual navigable band or changing the route abruptly.
   const dz=z-camera.position.z,dx=x-camera.position.x,dist=Math.hypot(dx,dz);
   if(dist<2.1){const sign=dx===0?(q.lane<.5?-1:1):Math.sign(dx);x=THREE.MathUtils.clamp(x+sign*(2.1-dist)*.55,l.minX+.2,l.maxX-.2);}
   q.x=Number.isFinite(q.x)?THREE.MathUtils.lerp(q.x,x,Math.min(1,dt*4)):x;q.z=z;
   const visible=Math.hypot(q.x-camera.position.x,z-camera.position.z)<(quality==='low'?48:70);
   q.g.visible=q.shadow.visible=visible;if(!visible)continue;active++;
   const y=heightAt(q.x,z);q.g.position.set(q.x,y,z);q.shadow.position.set(q.x,.024+y,z);
   const zAhead=THREE.MathUtils.clamp(z+q.dir*1.5,bounds.minZ,bounds.maxZ),n=walkLimits(zAhead),nextX=n.minX+(n.maxX-n.minX)*q.lane;
   q.g.rotation.y=Math.atan2(nextX-x,q.dir*1.5);
   q.mixer.setTime(time*q.speed/1.22+q.phase);
  }
 }
 return {count,update,stats:()=>({count,active,time,lod,clip:'walk',positions:agents.map(q=>[q.x,q.z,q.g.visible])}),dispose(){ktx.dispose();for(const q of agents){q.mixer.stopAllAction();q.g.removeFromParent();q.shadow.removeFromParent();}}};
}
