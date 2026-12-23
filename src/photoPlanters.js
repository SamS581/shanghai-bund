import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {planterLayout as L,planterEdge} from './planterLayout.js';
const cube=new THREE.BoxGeometry(1,1,1),obj=new THREE.Object3D();
export async function buildPhotoPlanters(scene,night=false){
 const l=new THREE.TextureLoader(),maps=await Promise.all(['planter-stone-2015','planter-leaves-2015','planter-grass-2015'].map(x=>l.loadAsync(assetUrl('materials/'+x+'.webp'))));
 maps.forEach(t=>{t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;});
 const stone=new THREE.MeshStandardMaterial({map:maps[0],roughness:.91,color:0xe0ded6,emissive:night?0x34291c:0,emissiveIntensity:night?.1:0});
 const leaves=new THREE.MeshStandardMaterial({map:maps[1],roughness:.98,color:0x9eae89,emissive:night?0x162009:0,emissiveIntensity:night?.15:0});
 const grass=new THREE.MeshStandardMaterial({map:maps[2],roughness:1.,color:0xa6b295});
 const metal=new THREE.MeshStandardMaterial({color:0x343c39,roughness:.7,metalness:.4});
 const groups={curb:[],cap:[],bed:[],bush:[],tuft:[],rail:[],post:[]};
 let seed=91457;const rand=()=>((seed=(1664525*seed+1013904223)>>>0)/4294967296);
 function add(list,x,y,z,w,h,d,a=0,rx=0,rz=0){obj.position.set(x,y,z);obj.rotation.set(rx,a,rz);obj.scale.set(w,h,d);obj.updateMatrix();list.push(obj.matrix.clone());}
 for(let z0=L.first;z0<L.last;z0+=L.period){
  const end=Math.min(z0+L.segment,L.last);
  for(let z=z0;z<end;z+=2.8){
   const q=Math.min(end,z+2.8),a=planterEdge(z),b=planterEdge(q);if(a===null||b===null||planterEdge((z+q)/2)===null||Math.abs(a-b)>4)continue;const x=(a+b)/2,mid=(z+q)/2,len=Math.hypot(b-a,q-z),rot=Math.atan2(b-a,q-z);
   add(groups.curb,x-.10,.27,mid,.38,.54,len+.015,rot);
   add(groups.cap,x-.16,.56,mid,.63,.07,len+.018,rot);
   add(groups.bed,x-L.width/2-.17,.10,mid,L.width-.32,.19,len+.02,rot);
   for(const h of [.55,.83,1.1])add(groups.rail,x-L.width,h,mid,.043,.042,len,rot);
   add(groups.post,a-L.width,.61,z,.065,1.12,.065,rot);
  }
  for(let z=z0+.8;z<end-.7;z+=L.bushSpacing){
   const edge=planterEdge(z);if(edge===null||planterEdge(z-.65)===null||planterEdge(z+.65)===null)continue;const x=edge-1.34+(rand()-.5)*.22,h=.90+rand()*.23,r=.67+rand()*.12;
   add(groups.bush,x,.17+h*.54,z,r,h*.65,r,rand()*6.28);
   for(let i=0;i<24;i++){
    const phi=rand()*Math.PI*2,theta=rand()*Math.PI*.78,rr=r*(.72+rand()*.19);
    const dx=Math.sin(theta)*Math.cos(phi)*rr,dz=Math.sin(theta)*Math.sin(phi)*rr,dy=Math.cos(theta)*h*.55;
    const size=.22+rand()*.16;add(groups.tuft,x+dx,.21+h*.48+dy,z+dz,size,size*(.8+rand()*.25),size,rand()*6.28,rand(),rand());
   }
  }
 }
 const crown=new THREE.IcosahedronGeometry(1,2);
 const pos=crown.attributes.position;for(let i=0;i<pos.count;i++){const x=pos.getX(i),y=pos.getY(i),z=pos.getZ(i),k=1+.025*Math.sin(19*x+13*y+17*z);pos.setXYZ(i,x*k,y*k,z*k);}
 crown.computeVertexNormals();
 function batch(key,geo,mat){const arr=groups[key];for(let off=0;off<arr.length;off+=160){const part=arr.slice(off,off+160),mesh=new THREE.InstancedMesh(geo,mat,part.length);part.forEach((m,i)=>mesh.setMatrixAt(i,m));mesh.computeBoundingSphere();mesh.receiveShadow=true;mesh.castShadow=key==='curb'||key==='bush';scene.add(mesh);}}
 batch('curb',cube,stone);batch('cap',cube,stone);batch('bed',cube,grass);batch('bush',crown,leaves);batch('tuft',new THREE.IcosahedronGeometry(1,1),leaves);batch('rail',cube,metal);batch('post',cube,metal);
 return {segments:Math.ceil((L.last-L.first)/L.period),shrubs:groups.bush.length,tufts:groups.tuft.length,length:L.last-L.first};
}
