import * as THREE from 'three';
import {assetUrl} from './assets.js';
import fit from '../data/reconstruction/promenade-planes.json' with {type:'json'};
const keys=['bank-east-upper-2015','bank-north-upper-2015','bank-north-bay-2015','peace-north-2015','peace-copper-2015'];
export async function loadPromenadeArchitecture(){
 const l=new THREE.TextureLoader(),textures=await Promise.all(keys.map(k=>l.loadAsync(assetUrl('facades/'+k+'.webp'))));
 for(const t of textures){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 return Object.fromEntries(keys.map((k,i)=>[k,textures[i]]));
}
const cube=new THREE.BoxGeometry(1,1,1),stone=new THREE.MeshStandardMaterial({color:0xb4a58b,roughness:.89}),trim=new THREE.MeshStandardMaterial({color:0xa49c88,roughness:.87});
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=true;o.receiveShadow=true;g.add(o);return o;}
function photo(t){const m=new THREE.MeshStandardMaterial({map:t,color:0xffffff,roughness:.94,emissiveMap:t,emissive:0xffffff,emissiveIntensity:.085,side:THREE.FrontSide});m.userData.fixedPhoto=true;return m;}
function panel(g,w,h,x,y,z,a,t){const o=new THREE.Mesh(new THREE.PlaneGeometry(w,h),photo(t));o.rotation.y=a;o.position.set(x,y,z);o.receiveShadow=true;g.add(o);return o;}
// Only the north-east corner and front direction are inferred from observed
// dense stereo. West/south extent, orthogonality and detailed roof are modeled.
export function addMeasuredBankUpper(scene,parent,maps){
 const d=fit.bankUpperGeometry,e=d.eastDirectionXZ,s=d.southDirectionXZ,p=d.northEastCornerXZ;
 const w=d.width,dep=d.depth,h=d.topY-d.baseY,c=[p[0]-e[0]*dep/2+s[0]*w/2,p[1]-e[1]*dep/2+s[1]*w/2];
 const g=new THREE.Group();scene.add(g);g.position.set(c[0],d.baseY,c[1]);g.rotation.y=Math.atan2(-e[1],e[0]);
 box(g,0,h/2,0,dep,h,w,stone);
 panel(g,w,h,dep/2+.045,h/2,0,Math.PI/2,maps['bank-east-upper-2015']);
 panel(g,dep,h,0,h/2,-w/2-.045,Math.PI,maps['bank-north-upper-2015']);
 // The period photograph shows an inset/recessed upper bay on the north
 // wall. Its depth and dimensions are approximate, not measured by the fit.
 box(g,-1.4,h*.39,-w/2-.56,6.1,h*.65,1.12,stone);
 panel(g,6.1,h*.65,-1.4,h*.39,-w/2-1.14,Math.PI,maps['bank-north-bay-2015']);
 box(g,0,h+.13,0,dep+.72,.36,w+.72,trim);
 box(g,0,h+.52,0,dep+.95,.40,w+.95,stone);
 box(g,0,h+.86,0,dep+1.38,.34,w+1.38,trim);
 for(let j=0;j<11;j++){
  const z=w*((j+.5)/11-.5);box(g,dep/2+.60,h+.66,z,.19,.65,.30,trim);
  const x=dep*((j+.5)/11-.5);box(g,x,h+.66,-w/2-.60,.30,.65,.19,trim);
 }
 // Attach to parent after world placement; normal city mesh batching keeps
 // the same global geometry without a duplicate scene branch.
 parent.attach(g);return g;
}
export function addPeaceNorth(scene,parent,maps,height){
 const a=new THREE.Vector2(-83.51,-173.63),b=new THREE.Vector2(-226.57,-191.07),d=b.clone().sub(a).normalize(),normal=new THREE.Vector2(-d.y,d.x).normalize(),w=26.0;
 const g=new THREE.Group();scene.add(g);const c=a.clone().addScaledVector(d,w/2).addScaledVector(normal,.22);g.position.set(c.x,0,c.y);g.rotation.y=Math.atan2(normal.x,normal.y);
 panel(g,w,height-.2,0,(height+.2)/2,.035,0,maps['peace-north-2015']);
 for(const y of [31.8,37.5,43.4,47.8])box(g,0,y,.07,w,.20,.42,trim);
 parent.attach(g);
}
export const promenadeArchitectureStats={bankCorner:fit.bankUpperGeometry.northEastCornerXZ,bankEastInliers:fit.fits.bankEast.inliers,bankNorthInliers:fit.fits.bankNorth.inliers,stereoViews:fit.metrics.length};
