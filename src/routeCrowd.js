// Generic, licensed synthetic humans, NOT captured or identified real visitors.
// Real walking clips, deterministic lanes, bounded visible population and ground
// contact. Assets delivered locally, no web requests.
import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {KTX2Loader} from 'three/addons/loaders/KTX2Loader.js';
import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import {clone} from 'three/addons/utils/SkeletonUtils.js';
import {centerX,edgeX,groundY,routeZ,measuredLamps} from './routeFixtures.js';
export async function createRouteCrowd({scene,renderer,origin,read,meta}){
 const group=new THREE.Group();scene.add(group);const urls=new Map(),manager=new THREE.LoadingManager();
 try{
  for(const name of [meta.basisJS,meta.basisWasm])urls.set(name,URL.createObjectURL(await read(name)));
  manager.setURLModifier(u=>urls.get(u.split('/').at(-1))??u);
  const ktx=new KTX2Loader(manager).detectSupport(renderer).setTranscoderPath('decoder/').setWorkerLimit(2);
  const loader=new GLTFLoader(manager).setKTX2Loader(ktx).setMeshoptDecoder(MeshoptDecoder);
  const assets=await Promise.all(meta.models.map(async s=>{const b=await (await read(s.file)).arrayBuffer();const a=await loader.parseAsync(b,'');return {...a,s}}));
  let seed=201621;const rand=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);
  const agents=[],materials=new Set(),geometry=new Set(),textures=new Set(),[lo,hi]=routeZ,L=hi-lo;
  // Prefer textured material in the existing display-referred photograph
  // environment. Actual lamp position supplies warm illumination at night.
  function prepare(root){
   root.updateMatrixWorld(true);const b=new THREE.Box3().setFromObject(root),h=Math.max(.01,b.max.y-b.min.y),c=b.getCenter(new THREE.Vector3());
   root.position.add(new THREE.Vector3(-c.x,-b.min.y,-c.z));
   root.traverse(o=>{if(!o.isMesh)return;geometry.add(o.geometry);const orig=Array.isArray(o.material)?o.material:[o.material];const converted=orig.map(m=>{if(m.map){m.map.colorSpace=THREE.NoColorSpace;textures.add(m.map)}const n=new THREE.MeshBasicMaterial({map:m.map,color:m.color?.clone()??new THREE.Color(1,1,1),side:m.side,vertexColors:m.vertexColors,alphaTest:m.alphaTest??0,toneMapped:false});n.userData.base=n.color.clone();materials.add(n);return n});o.material=Array.isArray(o.material)?converted:converted[0];o.frustumCulled=false;});
   return h;
  }
  const models=assets.map(a=>{const h=prepare(a.scene),clip=a.animations.find(c=>c.name.toLowerCase().includes('walk'));return {root:a.scene,h,clip,animated:!!clip}});
  const staticModels=models.filter(a=>!a.animated),movingModels=models.filter(a=>a.animated);if(!movingModels.length)throw Error('No walk animations');
  const shadowCanvas=document.createElement('canvas');shadowCanvas.width=64;shadowCanvas.height=64;const ctx=shadowCanvas.getContext('2d'),grad=ctx.createRadialGradient(32,32,0,32,32,32);grad.addColorStop(0,'rgba(0,0,0,0.38)');grad.addColorStop(.45,'rgba(0,0,0,0.20)');grad.addColorStop(1,'rgba(0,0,0,0)');ctx.fillStyle=grad;ctx.fillRect(0,0,64,64);const shadowTex=new THREE.CanvasTexture(shadowCanvas),shadowMat=new THREE.MeshBasicMaterial({map:shadowTex,transparent:true,depthWrite:false,toneMapped:false,polygonOffset:true,polygonOffsetFactor:-2}),shadowGeo=new THREE.PlaneGeometry(1.1,.75);
  function add(model,z,moving,lane,dir){
   const g=new THREE.Group(),root=clone(model.root);const scale=(1.58+rand()*.31)/model.h;root.scale.setScalar(scale);root.position.multiplyScalar(scale);g.add(root);group.add(g);const mixer=moving?new THREE.AnimationMixer(root):null;let duration=1;if(mixer){mixer.clipAction(model.clip).play();duration=model.clip.duration;}
   const sh=new THREE.Mesh(shadowGeo,shadowMat);sh.rotation.x=-Math.PI/2;group.add(sh);
   // Per-agent materials permit consistent spatial light; shared texture and
   // geometry remain immutable, limiting memory.
   const mat=[];root.traverse(o=>{if(o.isMesh){const a=Array.isArray(o.material)?o.material:[o.material];const b=a.map(m=>{const n=m.clone();n.userData.base=m.userData.base.clone();materials.add(n);mat.push(n);return n});o.material=Array.isArray(o.material)?b:b[0]}});
   agents.push({g,root,mixer,phase:rand()*duration,speed:.95+rand()*.45,z0:z,z,x:0,dir,lane,moving,sh,mat,yaw:lane>=3.5?Math.PI/2+(rand()-.5)*.75:(rand()*Math.PI*2)});
  }
  // Density uses only anonymous aggregated detection counts. A modest
  // 1.35 allowance for merged/occluded detections is an explicitly inferred
  // occupancy, not a count of actual people. Keep the earlier sparse option
  // for manifests without the measured density bands.
  if(meta.densityBands?.length){
   const bins=[[-4.5,-2.5],[-2.5,-.5],[-.5,1.5],[1.5,3.1],[3.5,4.5]];
   for(const b of meta.densityBands){
    const l=Math.max(lo,b.zStartM+.65),h=Math.min(hi,b.zEndM-.65);if(h<=l)continue;
    let count=Math.min(35,Math.max(2,Math.round((h-l)*Math.min(1.65,b.p75DetectedPer16M/16*1.35))));
    for(let j=0;j<count;j++){
     const z=l+(j+.20+rand()*.6)/count*(h-l);let k=0,v=rand();while(k<4&&v>b.fractionByBin[k]){v-=b.fractionByBin[k];k++}
     const [a0,b0]=bins[k],lane=a0+(b0-a0)*rand();const moving=k<4&&rand()<.67;const dir=rand()<.5?1:-1;
     const arr=moving?movingModels:staticModels;add(arr[Math.floor(rand()*arr.length)],z,moving,lane,dir);
    }
   }
  }else{
   for(let z=lo+3;z<hi-3;z+=7.4){let zz=z+(rand()-.5)*2.8;for(let j=0;j<(rand()>.35?2:1);j++){if(zz+j*0.92>=hi)break;add(staticModels[(Math.floor(rand()*staticModels.length))],zz+j*.92,false,4,1)}}
   const count=74;for(let i=0;i<count;i++){const z=lo+((i+.18+rand()*.64)/count)*L;const d=i%2?1:-1;add(movingModels[i%movingModels.length],z,true,d===1?-.95:1.10,d)}
  }
  let time=0,enabled=!!meta.default,mode='dusk',active=0;
  function update(camera,dt=0){
   time+=Math.max(0,Math.min(dt,.1));group.visible=enabled;active=0;if(!enabled)return;
   const cx=camera.position.x+origin.x,cz=camera.position.z+origin.z;const fwd=camera.getWorldDirection(new THREE.Vector3());const visible=[];
   for(const a of agents){
    const z=a.moving?lo+(((a.z0-lo+a.dir*a.speed*time)%L+L)%L):a.z0;
    let x=a.lane>=3.5&&!a.moving?edgeX(z)-1.15:centerX(z)+a.lane;
    if(a.moving){const d=Math.hypot(x-cx,z-cz);if(d<2.1)x+=Math.sign(x-cx||a.lane)*(2.1-d)*.75;x=THREE.MathUtils.clamp(x,centerX(z)-4.5,edgeX(z)-1.7);}
    const distance=Math.hypot(x-cx,z-cz);a.g.visible=a.sh.visible=false;const score=((x-cx)*fwd.x+(z-cz)*fwd.z)/Math.max(distance,.01);if(distance<62&&distance>.85&&(distance<7||score>-.25))visible.push({a,x,z,distance});
   }
   visible.sort((a,b)=>a.distance-b.distance);for(const {a,x,z} of visible.slice(0,meta.maxVisible??64)){a.g.visible=a.sh.visible=true;active++;
    const y=groundY(x,z);a.g.position.set(x-origin.x,y-origin.y,z-origin.z);a.sh.position.set(x-origin.x,y-origin.y+.014,z-origin.z);a.x=x;a.z=z;
    a.g.rotation.y=a.moving?Math.atan2(centerX(THREE.MathUtils.clamp(z+a.dir*.8,lo,hi))-centerX(z),a.dir*.8):a.yaw;a.mixer?.setTime(time*a.speed/1.2+a.phase);
    let flux=0;for(const l of measuredLamps){const d=(x-l.x)**2+(z-l.z)**2;if(d<900)flux+=l.h**3/Math.pow(d+l.h*l.h,1.5);}
    const c=mode==='night'?new THREE.Color(.40+.46*flux,.35+.46*flux,.27+.44*flux):mode==='day'?new THREE.Color(.90,.90,.92):new THREE.Color(.80+.12*flux,.78+.10*flux,.77+.08*flux);
    for(const m of a.mat)m.color.copy(m.userData.base).multiply(c);
   }
  }
  return {update,setEnabled(v){enabled=!!v;group.visible=enabled},setLighting(m){mode=m},stats:()=>({count:agents.length,walking:agents.filter(a=>a.moving).length,active,enabled,time,positions:agents.filter(a=>a.g.visible&&a.moving).map(a=>[a.x,a.z])}),dispose(){scene.remove(group);for(const a of agents)a.mixer?.stopAllAction();materials.forEach(m=>m.dispose());geometry.forEach(g=>g.dispose());textures.forEach(t=>t.dispose());shadowGeo.dispose();shadowMat.dispose();shadowTex.dispose();ktx.dispose();urls.forEach(u=>URL.revokeObjectURL(u))}};
 }catch(e){scene.remove(group);urls.forEach(u=>URL.revokeObjectURL(u));throw e}
}
