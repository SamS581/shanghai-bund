import * as THREE from 'three';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import {assetUrl} from './assets.js';
const material=(color,roughness=.65,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
const boxGeo=new THREE.BoxGeometry(1,1,1);
function box(g,x,y,z,w,h,d,m){const a=new THREE.Mesh(boxGeo,m);a.position.set(x,y,z);a.scale.set(w,h,d);g.add(a);return a;}
function piece(g,geo,x,y,z,m){const a=new THREE.Mesh(geo,m);a.position.set(x,y,z);g.add(a);return a;}
function line(g,a,b,r,m){const p=new THREE.Vector3(...a),q=new THREE.Vector3(...b),v=q.clone().sub(p),o=new THREE.Mesh(new THREE.CylinderGeometry(r,r,v.length(),6),m);o.position.copy(p).add(q).multiplyScalar(.5);o.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),v.normalize());g.add(o);}
function hull(sections){
 const pos=[],ix=[],N=10;
 for(const [z,w,top,bottom] of sections){
  const cross=[[-1,1],[-1,.67],[-.9,.25],[-.55,.03],[0,0],[.55,.03],[.9,.25],[1,.67],[1,1],[0,1]];
  for(const [x,y] of cross)pos.push(x*w,bottom+y*(top-bottom),z);
 }
 for(let j=0;j<sections.length-1;j++)for(let i=0;i<N;i++){const a=j*N+i,b=j*N+(i+1)%N,c=a+N,d=b+N;ix.push(a,b,c,b,d,c);}
 for(let i=1;i<N-1;i++){ix.push(0,i+1,i);const a=(sections.length-1)*N;ix.push(a,a+i,a+i+1);}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setIndex(ix);g.computeVertexNormals();return g;
}
function rail(g,z0,z1,x,y,m){
 line(g,[x,y,z0],[x,y,z1],.055,m);for(let z=z0;z<z1;z+=1.5)line(g,[x,y-.85,z],[x,y,z],.035,m);
}
function wake(g,length,beam,night){
 const c=document.createElement('canvas');c.width=256;c.height=256;const ctx=c.getContext('2d');let seed=12345;const rand=()=>((seed=(seed*1664525+1013904223)>>>0)/4294967296);
 for(let i=0;i<70;i++){const t=rand(),side=rand()>.5?1:-1;const x=128+side*(17+100*t)+(rand()-.5)*12,y=12+t*224;ctx.strokeStyle='rgba(226,241,240,'+((1-t)*(.12+rand()*.16)).toFixed(3)+')';ctx.lineWidth=1+rand()*3;ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x+side*(12+rand()*16),y+10+rand()*8);ctx.stroke();}
 const tex=new THREE.CanvasTexture(c);tex.colorSpace=THREE.SRGBColorSpace;const mesh=new THREE.Mesh(new THREE.PlaneGeometry(beam*3.4,length*1.45),new THREE.MeshBasicMaterial({map:tex,transparent:true,depthWrite:false,opacity:night?.48:.78,toneMapped:false}));mesh.rotation.x=-Math.PI/2;mesh.position.set(0,.035,-length*1.19);g.add(mesh);
}
// Batch each rigid ship by material and vertex layout before animation.
function batchVessel(g){
 const groups=new Map();
 for(const o of [...g.children]){
  if(!o.isMesh||o.material.transparent)continue;
  o.updateMatrix();const a=o.geometry.clone().applyMatrix4(o.matrix);
  const geo=a.index?a.toNonIndexed():a;
  const k=o.material.uuid+':'+Object.keys(geo.attributes).sort().join(',');
  const entry=groups.get(k)||{mat:o.material,list:[],nodes:[]};entry.list.push(geo);entry.nodes.push(o);groups.set(k,entry);
 }
 for(const {mat,list,nodes} of groups.values())if(list.length>1){
  const geo=mergeGeometries(list,false);if(!geo)continue;
  for(const o of nodes)g.remove(o);g.add(new THREE.Mesh(geo,mat));
 }
 return g;
}
export async function buildCaptain8(scene,night){
 // Shanghai tourism describes a three-deck vessel with three masts;
 // published dimensions are 66 m long, 12.8 m beam and 31.7 m highest mast.
 // Authored 3D appearance from photographs; not a surveyed or live vessel.
 const g=new THREE.Group();scene.add(g),g.name='Chuan Zhang 8 · historical photo-informed cruise boat';
 const white=material(0xe3e0d7,.72),navy=material(0x233c56,.55,.12),glass=material(0x405767,.3,.18),deck=material(0x74694f,.84),blue=material(0x325e84,.48,.3),metal=material(0xb6b3a7,.37,.45);
 const led=new THREE.MeshBasicMaterial({color:night?0x2583ff:0x527da1,toneMapped:false});const warm=new THREE.MeshStandardMaterial({color:0x516069,emissive:night?0xffae5c:0x000000,emissiveIntensity:night?2.0:0,roughness:.56});
 const sections=[[-33,.35,5.3,-1.25],[-31,3.4,5.05,-1.4],[-27,5.6,4.8,-1.65],[-19,6.35,4.5,-1.75],[-6,6.4,4.4,-1.75],[12,6.25,4.3,-1.7],[23,5.55,4.25,-1.6],[29,3.6,4.4,-1.4],[33,.25,4.9,-1.12]];
 piece(g,hull(sections),0,0,0,navy);
 box(g,0,4.45,0,12.1,.4,55,white);
 // stepped stern, broad lower cabin and two upper deck sections
 piece(g,new RoundedBoxGeometry(11.35,3.55,47,2,.35),0,6.25,-2,white);
 piece(g,new RoundedBoxGeometry(9.4,2.65,33,2,.25),0,9.25,-7,white);
 piece(g,new RoundedBoxGeometry(7.15,2.25,16,2,.25),0,11.6,-17,white);
 box(g,0,13.0,-17,7.8,.35,18.5,deck);box(g,0,10.7,-7,9.9,.32,34,deck);
 for(const side of [-1,1]){
  for(let z=-23;z<=19;z+=2.75)box(g,side*5.72,6.53,z,.07,1.7,1.85,warm);
  for(let z=-21;z<=7;z+=2.75)box(g,side*4.77,9.4,z,.08,1.42,1.84,warm);
  for(let z=-24;z<=-11;z+=2.7)box(g,side*3.64,11.58,z,.07,1.35,1.7,warm);
  rail(g,-26,26,side*6.05,5.44,metal);rail(g,-25,9,side*4.95,11.4,metal);rail(g,-25,-8,side*3.9,13.75,metal);
  line(g,[side*6.35,4.3,-29],[side*6.35,4.3,29],night?.13:.08,night?led:white);
  line(g,[side*5.7,8,-23],[side*5.7,8,19],night?.105:.06,night?led:white);
 }
 const masts=[[-19,27.8],[-4,31.7],[16,27.2]];
 for(const [z,height] of masts){
  line(g,[0,10,z],[0,height,z],.22,night?led:blue);
  for(const [dy,half] of [[-2.3,3.1],[-5.8,4.2],[-9.6,4.9]])line(g,[-half,height+dy,z],[half,height+dy,z],.09,night?led:metal);
  for(const side of [-1,1]){
   for(const target of [-26,25])line(g,[0,height-2,z],[side*5.7,5.7,target],.035,night?led:metal);
   line(g,[0,height,z],[side*4.7,11.2,z+7],.038,night?led:metal);
  }
 }
 if(night){const t=await new THREE.TextureLoader().loadAsync(assetUrl('models/captain8-night-hull.webp'));t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;
  const m=new THREE.MeshBasicMaterial({map:t,alphaTest:.16,side:THREE.DoubleSide,toneMapped:false});const panel=piece(g,new THREE.PlaneGeometry(65.5,14.8),6.47,7.5,0,m);panel.rotation.y=Math.PI/2;
 }
 wake(g,66,12.8,night);return batchVessel(g);
}
export function buildShanghaiFerry(scene,night){
 const g=new THREE.Group();g.name='Shanghai passenger ferry · photo-informed approximation';scene.add(g);
 const red=material(0xb82329,.48,.2),white=material(0xe1ddd4),glass=material(0x314650,.23,.35),rubber=material(0x272c2e,.9),steel=material(0x888e8f,.42,.4);
 if(night){glass.emissive.setHex(0xbca37d);glass.emissiveIntensity=.38;}
 piece(g,hull([[-15,.4,1.65,-.8],[-13,3.1,1.4,-1.0],[-7,4.1,1.4,-1.2],[5,4.1,1.4,-1.2],[12,3.3,1.55,-1.0],[15,.32,1.9,-.75]]),0,0,0,red);
 // The observed shuttle has a low, curved superstructure that sweeps
 // down to the bow, rather than two rectangular decks.
 piece(g,hull([[-12,3.55,6.1,1.6],[-10,3.68,6.4,1.6],[-5,3.68,6.55,1.6],[0,3.67,6.4,1.6],[4,3.57,5.85,1.6],[7,3.45,5.0,1.6],[10,3.12,3.95,1.6],[12,2.78,2.65,1.65]]),0,0,0,red);
 const windowFrame=material(0xd9d7cd,.6),tinted=glass;
 for(const side of [-1,1]){
  for(let z=-10.0;z<6.5;z+=1.55){box(g,side*3.70,3.05,z,.09,1.52,1.20,windowFrame);box(g,side*3.77,3.05,z,.07,1.35,1.03,tinted);}
  for(let z=-9.5;z<.5;z+=1.5){box(g,side*3.70,5.13,z,.09,1.35,1.18,windowFrame);box(g,side*3.77,5.13,z,.07,1.18,1.00,tinted);}
  rail(g,-11,12,side*3.95,2.5,steel);
 }
 // Modeled panoramic bridge with angled windshield and rounded white cap.
 piece(g,new RoundedBoxGeometry(5.35,1.7,5.0,3,.5),0,7.18,1.55,white);
 for(let k=-2;k<=2;k++){const o=box(g,k*.94,7.25,4.08,.80,1.29,.13,tinted);o.rotation.x=-.40;}
 for(const side of [-1,1]){box(g,side*2.68,7.3,1.5,.10,1.15,3.2,tinted);}
 piece(g,new RoundedBoxGeometry(5.8,.25,5.45,2,.11),0,8.12,1.55,white);
 for(let k=-2;k<=2;k++){const o=box(g,k*1.03,3.0,10.62,.87,1.37,.13,tinted);o.rotation.x=-.38;}
 box(g,0,2.15,13,.5,.32,.7,white);line(g,[0,8,2],[0,10.7,2],.08,steel);line(g,[-1.5,9.8,2],[1.5,9.8,2],.065,steel);wake(g,30,8.2,night);return batchVessel(g);
}
