import * as THREE from 'three';
import {assetUrl} from './assets.js';
import layout from '../data/north-rail-layout.json' with {type:'json'};
// Local estimated railing from ground-contact rays in the real 2018 panorama.
const samples=layout.smoothedRail;
function xAt(z){for(let i=1;i<samples.length;i++)if(z<=samples[i][1]){const a=samples[i-1],b=samples[i],t=THREE.MathUtils.clamp((z-a[1])/(b[1]-a[1]),0,1);return THREE.MathUtils.lerp(a[0],b[0],t);}return samples.at(-1)[0];}
const yawAt=z=>Math.atan2(xAt(z+.3)-xAt(z-.3),.6);
const cube=new THREE.BoxGeometry(1,1,1);
export async function buildNorthRail(scene,night=false,elevation=0){
 const loader=new THREE.TextureLoader(),[map,normalMap]=await Promise.all(['north-rail-stone.webp','north-rail-stone-normal.webp'].map(k=>loader.loadAsync(assetUrl('materials/'+k))));map.colorSpace=THREE.SRGBColorSpace;map.anisotropy=8;normalMap.anisotropy=8;
 const stone=new THREE.MeshStandardMaterial({color:0xffffff,map,normalMap,normalScale:new THREE.Vector2(.26,.26),roughness:.91}),
 metal=new THREE.MeshStandardMaterial({color:0x30383c,metalness:.55,roughness:.58}),dark=new THREE.MeshStandardMaterial({color:0x435057,roughness:.77,metalness:.3});
 const lum=new THREE.MeshStandardMaterial({color:0xe8e5d5,roughness:.4,emissive:night?0xffeed6:0,emissiveIntensity:night?4:0});
 const plainStone=new THREE.MeshStandardMaterial({color:0x96938f,roughness:.91}),stoneFront=[stone,plainStone,plainStone,plainStone,plainStone,plainStone];
 const g=new THREE.Group();g.name='Photo-guided local west railing';g.position.y=elevation;scene.add(g);
 function box(x,y,z,w,h,d,m,yaw=0){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.y=yaw;o.castShadow=true;o.receiveShadow=true;g.add(o);return o}
 let panels=0,lamps=0;
 const isBlock=z=>layout.blocks.some(b=>Math.abs(z-b.z)<b.length/2+.15);
 const z0=samples[0][1],z1=samples.at(-1)[1];
 for(let z=z0;z<z1;z+=1.45){const end=Math.min(z1,z+1.45),mid=(end+z)/2;if(isBlock(mid))continue;const x=(xAt(z)+xAt(end))/2,len=Math.hypot(xAt(end)-xAt(z),end-z),a=Math.atan2(xAt(end)-xAt(z),end-z);
  box(x,.06,mid,.43,.12,len+.02,plainStone,a);for(const y of [.30,.54,.78,1.02])box(x,y,mid,.043,.045,len+.02,metal,a);box(x,1.14,mid,.085,.055,len+.03,metal,a);
  for(const k of [z,end])if(!isBlock(k))box(xAt(k),.62,k,.075,1.13,.075,metal,yawAt(k));panels++;
 }
 let glowTex=null;if(night){const c=document.createElement('canvas');c.width=c.height=64;const ctx=c.getContext('2d'),r=ctx.createRadialGradient(32,32,1,32,32,32);r.addColorStop(0,'rgba(255,247,220,.8)');r.addColorStop(.12,'rgba(255,238,195,.35)');r.addColorStop(.55,'rgba(255,225,174,.06)');r.addColorStop(1,'rgba(255,225,174,0)');ctx.fillStyle=r;ctx.fillRect(0,0,64,64);glowTex=new THREE.CanvasTexture(c);glowTex.colorSpace=THREE.SRGBColorSpace;}
 for(const b of layout.blocks){const x=xAt(b.z),yaw=yawAt(b.z);
  box(x,b.height*.5,b.z,.58,b.height,b.length,stoneFront,yaw);
  box(x,b.height-.035,b.z,.64,.07,b.length+.06,plainStone,yaw);
  // The source shows flat-sided modern posts mounted to the broad stone base,
  // not the generic conical river lantern.
  if(b.lamp){const height=3.87;box(x,(height+b.height)/2,b.z,.16,height-b.height,.19,dark,yaw);box(x,height-.06,b.z,.23,.32,.29,dark,yaw);box(x+.13,height-.04,b.z,.035,.23,.17,lum,yaw);box(x,height+.11,b.z,.26,.055,.31,dark,yaw);lamps++;
   if(night){const light=new THREE.PointLight(0xffe8c5,78,15,2);light.position.set(x+.18,height-.12,b.z);g.add(light);
    const s=new THREE.Sprite(new THREE.SpriteMaterial({map:glowTex,transparent:true,depthWrite:false,blending:THREE.AdditiveBlending,toneMapped:false}));s.position.copy(light.position);s.scale.set(1.45,1.45,1);g.add(s);}
  }
 }
 return {panels,blocks:layout.blocks.length,lamps,length:z1-z0};
}
