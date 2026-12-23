import * as THREE from 'three';
import {assetUrl} from './assets.js';
// Approximate from mapped facade widths, source photographs and seven-storey massing.
export const northernHeights={'177930855':27.8,'177931019':28.1};
const cube=new THREE.BoxGeometry(1,1,1);
const mat=(color,roughness=.83)=>new THREE.MeshStandardMaterial({color,roughness});
const stone=mat(0xb7b4aa),trim=mat(0xc6c1b8),dark=mat(0x455052,.5),metal=mat(0x747d7e,.48);
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=true;o.receiveShadow=true;g.add(o);return o;}
function cyl(g,x,y,z,r1,r2,h,m){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,18),m);o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;g.add(o);return o;}
export async function loadNorthernLandmarks(night=false,detail=true){
 const paths=night?['no27-night',detail?'no26-night-detail':'no26-night']:['no27-east','no27-corner','no26-east'],l=new THREE.TextureLoader();
 const ts=await Promise.all(paths.map(n=>l.loadAsync(assetUrl('facades/'+n+'.webp'))));
 for(const t of ts){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 return Object.fromEntries(paths.map((n,i)=>[n,ts[i]]));
}
function panel(g,w,h,t,x=.32,offset=0,night=false){if(!t)return;const m=night?new THREE.MeshBasicMaterial({map:t,alphaTest:.35,side:THREE.DoubleSide,toneMapped:false}):new THREE.MeshStandardMaterial({map:t,roughness:.86,alphaTest:.35,side:THREE.DoubleSide});m.userData.fixedPhoto=true;const o=new THREE.Mesh(new THREE.PlaneGeometry(w,h),m);o.rotation.y=Math.PI/2;o.position.set(x,h/2,offset);o.receiveShadow=true;g.add(o);}
function cornerPanel(scene,a,b,h,texture){if(!texture)return;const dx=b[0]-a[0],dz=b[1]-a[1],w=Math.hypot(dx,dz);const n=new THREE.Vector2(-dz,dx).normalize(),m=new THREE.MeshStandardMaterial({map:texture,alphaTest:.35,roughness:.88,side:THREE.DoubleSide});m.userData.fixedPhoto=true;
 const o=new THREE.Mesh(new THREE.PlaneGeometry(w,h),m);o.position.set((a[0]+b[0])/2+n.x*.28,h/2,(a[1]+b[1])/2+n.y*.28);o.rotation.y=Math.atan2(n.x,n.y);o.receiveShadow=true;scene.add(o);return o;}
export function addNorthernLandmark(scene,b,e,night,maps){
 if(!e||maps?.northernEnabled===false)return null;
 const g=new THREE.Group(),w=e.len,t=maps?.northern??{};g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 if(b.id==='177930855'){
  const h=31.6;
  // The photo shows four giant Corinthian column shafts, broad low arches,
  // a deep projecting cornice and a stepped central two-storey roof crest.
  box(g,-1.95,29.3,0,4.4,3.6,w*.35,stone);
  box(g,-2.0,31.3,0,4.7,.6,w*.36,trim);
  if(!night||!t['no27-night']){box(g,.42,20.4,0,1.05,.68,w,trim);box(g,.27,11.5,0,.62,.42,w,trim);}
  // Directly photographed stone surface supplies detailed column coloration;
  // shallow profiled pilasters add actual parallax without occluding it.
  if(!night||!t['no27-night'])for(const z of [-.25,-.10,.055,.21].map(x=>x*w)){
   cyl(g,.43,15.3,z,.43,.49,7.3,stone);box(g,.44,11.55,z,.63,.4,1.05,trim);box(g,.44,19.0,z,.78,.45,1.1,trim);
  }
  panel(g,w,h,t[night?'no27-night':'no27-east'],night?.7:.26,0,night);
  const q=cornerPanel(scene,[-50.59,-315.07],[-58.02,-322.18],27.8,t['no27-corner']);if(q)g.attach(q);
 }else{
  const h=31.2;
  // Recessed central terrace and two roof pavilions following the source.
  for(const side of [-1,1]){box(g,-1.55,29.5,side*w*.33,3.5,3.4,w*.28,stone);box(g,-1.55,31.12,side*w*.33,3.8,.44,w*.30,trim);}
  if(!night||!(t['no26-night-detail']||t['no26-night'])){box(g,.30,26.1,0,.88,.52,w,trim);box(g,.30,10.7,0,.65,.36,w,trim);}
  for(const z of [-.18,-.065,.065,.18].map(x=>x*w))cyl(g,.44,25,z,.19,.22,2.9,trim);
  for(const side of [-1,1])box(g,.41,26.0,side*w*.33,.52,.20,w*.23,metal);
  panel(g,w,h,night?(t['no26-night-detail']||t['no26-night']):t['no26-east'],night?.52:.25,0,night);
 }
 return g;
}
