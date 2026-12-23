import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {shoreline,promenade} from './geography.js';
// Photo-informed estimates from Soramimi's 2015 north and central promenade
// photographs. The geometry is authored rather than measured point-for-point.
export const waterfrontLayout=Object.freeze({pierSpacing:8.1,railHeight:1.04,curbHeight:.22,supportInterval:1.25,lampHeight:4.38,bandSpacing:6.2,bandWidth:.67,tileRepeat:[2.2,1.22]});
const L=waterfrontLayout,first=-450,finish=450;
export function waterfrontLampPositions(){
 const out=[];for(let z=first;z<finish;z+=L.pierSpacing*3)out.push([shoreline(z)[0]-.62,L.lampHeight-.24,z]);return out;
}
export async function loadWaterfrontMaterials(night){
 const loader=new THREE.TextureLoader(),args=['waterfront-granite-color','waterfront-granite-normal','waterfront-band-color','waterfront-band-normal'];
 const tex=await Promise.all(args.map(k=>loader.loadAsync(assetUrl('materials/'+k+'.webp'))));
 tex.forEach((t,i)=>{t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;if(i%2===0)t.colorSpace=THREE.SRGBColorSpace;});
 tex[0].repeat.set(3/L.tileRepeat[0],3/L.tileRepeat[1]);tex[1].repeat.copy(tex[0].repeat);
 tex[2].repeat.set(1.4,1.4);tex[3].repeat.copy(tex[2].repeat);
 const tile=new THREE.MeshStandardMaterial({map:tex[0],normalMap:tex[1],normalScale:new THREE.Vector2(.28,.28),roughness:.9,color:0xffffff});
 const band=new THREE.MeshStandardMaterial({map:tex[2],normalMap:tex[3],normalScale:new THREE.Vector2(.2,.2),roughness:.92,color:0xd9dbda});
 return {tile,band};
}
function addBatch(scene,geometry,material,transforms){
 if(!transforms.length)return;
 for(let off=0;off<transforms.length;off+=250){
  const slice=transforms.slice(off,off+250),m=new THREE.InstancedMesh(geometry,material,slice.length);
  slice.forEach((t,i)=>m.setMatrixAt(i,t));m.computeBoundingSphere();m.receiveShadow=true;scene.add(m);
 }
}
export function buildWaterfrontRail(scene,stone,night=false){
 const dark=new THREE.MeshStandardMaterial({color:0x272d2c,roughness:.64,metalness:.48});
 const hand=new THREE.MeshStandardMaterial({color:0x3b4140,roughness:.49,metalness:.57});
 const glass=new THREE.MeshStandardMaterial({color:0xe0e0c9,roughness:.2,metalness:.03,emissive:night?0xffdfad:0x000000,emissiveIntensity:night?2.3:0});
 const pier=[],curb=[],wall=[],bars=[],uprights=[],handrails=[],poles=[],shades=[],caps=[],ribs=[];
 const obj=new THREE.Object3D(),up=new THREE.Vector3(0,1,0);
 function box(list,x,y,z,w,h,d,yaw=0){
  obj.position.set(x,y,z);obj.rotation.set(0,yaw,0);obj.scale.set(w,h,d);obj.updateMatrix();list.push(obj.matrix.clone());
 }
 function beam(list,a,b,w,d,cylinder=false){
  const p=new THREE.Vector3(...a),q=new THREE.Vector3(...b),delta=q.clone().sub(p);
  obj.position.copy(p).lerp(q,.5);obj.quaternion.setFromUnitVectors(up,delta.clone().normalize());
  obj.scale.set(w,delta.length(),d);obj.updateMatrix();list.push(obj.matrix.clone());
 }
 const edge=z=>shoreline(z)[0]-.50;
 for(let z=first;z<finish;z+=L.pierSpacing){
  const end=Math.min(finish,z+L.pierSpacing),cx=edge(z),a=Math.atan2(edge(z+.1)-cx,.1);
  box(pier,cx-.12,.51,z,.69,1.02,.66,a);box(pier,cx-.12,1.025,z,.75,.06,.73,a);
  const segments=Math.ceil((end-z)/1.5);
  for(let k=0;k<segments;k++){
   const z0=z+(end-z)*k/segments,z1=z+(end-z)*(k+1)/segments,p=edge(z0),q=edge(z1),mid=(z0+z1)/2,angle=Math.atan2(q-p,z1-z0),length=Math.hypot(q-p,z1-z0);
   box(curb,(p+q)/2-.09,.105,mid,.46,.21,length+.015,angle);
   box(wall,(p+q)/2+.46,-.48,mid,.66,1.09,length+.025,angle);
   for(let y of [.35,.49,.63,.77]){
    const slant=.29*(1-(y-.22)/.82);
    beam(bars,[p-slant,y,z0],[q-slant,y,z1],.019,.019,true);
   }
   beam(handrails,[p,1.01,z0],[q,1.01,z1],.052,.052,true);
  }
  const n=Math.floor((end-z-.9)/L.supportInterval);
  for(let j=0;j<n;j++){
   const t=z+.64+(j+.5)*(end-z-1.28)/n,x=edge(t);
   beam(uprights,[x-.32,.21,t],[x-.015,1.00,t],.09,.047);
   // Slightly raised reinforcing web along each raked support.
   beam(uprights,[x-.26,.24,t],[x+.025,.98,t],.035,.065);
  }
 }
 const lampXs=waterfrontLampPositions();
 for(let i=0;i<lampXs.length;i++){
  const [x,_,z]=lampXs[i];
  beam(poles,[x,1.05,z],[x,3.70,z],.056,.056,true);
  box(shades,x,4.015,z,.186,.64,.186);
  box(caps,x,4.36,z,.226,.075,.226);
  box(caps,x,3.69,z,.12,.09,.12);
  for(let j=0;j<6;j++){
   const a=j*Math.PI/3,px=Math.cos(a),pz=Math.sin(a);
   beam(ribs,[x+.105*px,3.70,z+.105*pz],[x+.186*px,4.34,z+.186*pz],.012,.012,true);
  }
 }
 const boxGeo=new THREE.BoxGeometry(1,1,1),cyl=new THREE.CylinderGeometry(1,1,1,12);
 addBatch(scene,boxGeo,stone,pier);addBatch(scene,boxGeo,stone,curb);addBatch(scene,boxGeo,stone,wall);
 addBatch(scene,cyl,dark,bars);addBatch(scene,boxGeo,dark,uprights);addBatch(scene,cyl,hand,handrails);
 addBatch(scene,cyl,dark,poles);
 addBatch(scene,new THREE.CylinderGeometry(1,.62,1,12),glass,shades);
 addBatch(scene,new THREE.CylinderGeometry(.72,1,1,16),dark,caps);
 addBatch(scene,cyl,dark,ribs);
 return {piers:pier.length/2,slantedSupports:uprights.length/2,lamps:lampXs.length,spacing:L.pierSpacing,bandSpacing:L.bandSpacing,photoPaving:true};
}
