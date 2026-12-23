import * as THREE from 'three';
import {shoreline} from './geography.js';

// Authored approximation of Bund lamps, planter walls, greenery and curb details.
// These are not surveyed street-furniture locations.
const mat=(color,roughness=.75,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
let seed=3201;
function rand(){seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
function batch(scene,geo,items,material,shadow=false){
 if(!items.length)return;
 const mesh=new THREE.InstancedMesh(geo,material,items.length),o=new THREE.Object3D();
 items.forEach(([x,y,z,sx,sy,sz,a=0],i)=>{o.position.set(x,y,z);o.scale.set(sx,sy,sz);o.rotation.y=a;o.updateMatrix();mesh.setMatrixAt(i,o.matrix)});
 mesh.castShadow=shadow;mesh.receiveShadow=true;scene.add(mesh);return mesh;
}
export function buildStreet(scene){
 const stone=mat(0xb7b8b5),metal=mat(0x3e484a,.55,.55),bark=mat(0x685d4b),leaves=[mat(0x557446),mat(0x617d48),mat(0x394f35)],lamp=mat(0xe0ddc9,.35),mark=mat(0xe5e3d8);
 const cube=new THREE.BoxGeometry(1,1,1),cyl=new THREE.CylinderGeometry(1,1,1,10),leaf=new THREE.IcosahedronGeometry(1,1);
 const bases=[],posts=[],tops=[],trunks=[],trees=[[],[],[]],hedges=[],planters=[],lanes=[],curbs=[];
 for(let z=-430;z<430;z+=24){
  const w=shoreline(z)[0],x=w-16.7;
  bases.push([x,.12,z,.52,.24,.52]);posts.push([x,2.1,z,.07,4.0,.07]);tops.push([x,4.3,z,.19,.42,.19]);
  planters.push([w-20.2,.26,z+5,1.7,.52,12]);for(let q=0;q<8;q++)hedges.push([w-20.2,.71,z+q*1.4,.95,.47,.88,rand()*6.28]);
  // street-side planted trees, away from the navigable 16 m path
  const tx=w-39-rand()*1.2,tz=z+8,h=3.5+rand()*1.3;
  trunks.push([tx,h/2,tz,.22,h,.22]);
  for(let i=0;i<8;i++){const a=rand()*Math.PI*2,r=rand()*1.9;trees[i%3].push([tx+Math.cos(a)*r,h+rand()*1.3,tz+Math.sin(a)*r,1.2+rand()*.9,1.3+rand()*.6,1.2+rand()*.9,a])}
 }
 for(let z=-440;z<440;z+=6){
  let w=shoreline(z)[0],w2=shoreline(z+6)[0],a=Math.atan2(w2-w,6),x=(w+w2)/2;
  lanes.push([x-27,.003,z+3,.13,.012,2.8,a]);
  curbs.push([x-19.25,.04,z+3,.24,.12,6.05,a],[x-36,.04,z+3,.24,.12,6.05,a])
 }
 batch(scene,cube,bases,stone);batch(scene,cyl,posts,metal);batch(scene,cyl,tops,lamp);batch(scene,cyl,trunks,bark,true);batch(scene,cube,planters,stone);
 for(let i=0;i<3;i++)batch(scene,leaf,trees[i],leaves[i],true);
 batch(scene,leaf,hedges,leaves[2]);batch(scene,cube,lanes,mark);batch(scene,cube,curbs,stone);
}
