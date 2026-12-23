import * as THREE from 'three';
import {assetUrl} from './assets.js';
export const signalTowerId='440730276';
export async function loadSignalTower(){
 const loader=new THREE.TextureLoader(),maps=await Promise.all(['gutzlaff-brick-upper','gutzlaff-shaft-stone'].map(n=>loader.loadAsync(assetUrl('materials/'+n+'.webp'))));
 for(const t of maps){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;t.wrapS=t.wrapT=THREE.RepeatWrapping;}
 maps[0].repeat.set(2,2);maps[1].repeat.set(5,4);return maps;
}
// 36.8 m observation tower plus estimated 13 m signal mast. The mapped
// footprint controls the podium footprint; ornament is photo-informed.
export function makeSignalTower(b,maps,night=false){
 const group=new THREE.Group(),[a,c,d,e]=b.ring;group.position.set((a[0]+c[0]+d[0]+e[0])/4,0,(a[1]+c[1]+d[1]+e[1])/4);
 group.rotation.y=Math.atan2(-(c[1]-a[1]),c[0]-a[0]);const width=Math.hypot(c[0]-a[0],c[1]-a[1]),depth=Math.hypot(d[0]-c[0],d[1]-c[1]);
 const stone=new THREE.MeshStandardMaterial({color:0xe1d5bf,map:maps[1],roughness:.9,emissive:night?0x9b7344:0,emissiveIntensity:night?.18:0}),brick=new THREE.MeshStandardMaterial({color:0xffffff,map:maps[0],roughness:.93,emissive:night?0x70502d:0,emissiveIntensity:night?.18:0}),trim=new THREE.MeshStandardMaterial({color:0xd5d2c8,roughness:.87,emissive:night?0xc7a375:0,emissiveIntensity:night?.17:0}),red=new THREE.MeshStandardMaterial({color:0x604137,roughness:.83,emissive:night?0x502d1d:0,emissiveIntensity:night?.22:0}),metal=new THREE.MeshStandardMaterial({color:0x2b3030,roughness:.65,metalness:.45}),glass=new THREE.MeshStandardMaterial({color:0x202724,roughness:.4,emissive:night?0x6d5b31:0,emissiveIntensity:night?.4:0});
 function mesh(geo,mat,x,y,z){const o=new THREE.Mesh(geo,mat);o.position.set(x,y,z);o.receiveShadow=true;group.add(o);return o;}
 function box(x,y,z,w,h,d,m){return mesh(new THREE.BoxGeometry(w,h,d),m,x,y,z);}
 function cyl(x,y,z,a,b,h,m,n=32){return mesh(new THREE.CylinderGeometry(a,b,h,n),m,x,y,z);}
 function line(a,b,r,mat=metal){const p=new THREE.Vector3(...a),q=new THREE.Vector3(...b),dir=q.clone().sub(p),o=cyl(...p.clone().lerp(q,.5).toArray(),r,r,dir.length(),mat,8);o.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),dir.normalize());return o;}
 box(0,3.8,0,width,7.6,depth,brick);box(0,.3,0,width+.35,.6,depth+.35,trim);box(0,7.6,0,width+.45,.55,depth+.45,trim);
 for(const x of [-width/2+.3,width/2-.3])for(const z of [-depth/2+.3,depth/2-.3]){box(x,3.8,z,.65,7.5,.65,trim);box(x,6.98,z,.9,.35,.9,trim);}
 for(const side of [-1,1]){
  for(const y of [2.2,5.6])box(0,y,side*(depth/2+.04),1.52,2.7,.13,glass);
  for(const z of [-depth*.32,0,depth*.32])for(const y of [2.2,5.6]){box(side*(width/2+.04),y,z,.13,2.52,1.1,glass);box(side*(width/2+.1),y+1.35,z,.25,.28,1.45,trim);}
  const arch=mesh(new THREE.TorusGeometry(1.2,.18,8,24,Math.PI),trim,0,7.7,side*(depth/2+.2));arch.rotation.y=side<0?Math.PI:0;
 }
 const z=-depth*.17;
 cyl(0,8.1,z,3.35,3.6,.95,trim);cyl(0,9.3,z,2.1,3.0,1.45,stone);cyl(0,10.26,z,2.05,2.13,.4,trim);
 cyl(0,22.35,z,1.72,2.05,24.2,stone);for(const y of [16.3,23.7,31.2])cyl(0,y,z,1.99-(y-10)*.011,2.03-(y-10)*.011,.58,red);
 cyl(0,35.05,z,2.04,1.72,1.3,trim);cyl(0,35.88,z,2.42,2.04,.46,red);cyl(0,36.4,z,2.42,2.42,.58,red);
 for(let i=0;i<16;i++){const t=i*Math.PI/8;box(1.86*Math.cos(t),34.85,z+1.86*Math.sin(t),.27,.73,.27,trim);}
 for(const y of [10.6,36.72]){const radius=y<20?3.0:2.43;for(let i=0;i<16;i++){const t=i*Math.PI/8,u=(i+1)*Math.PI/8;line([radius*Math.cos(t),y,z+radius*Math.sin(t)],[radius*Math.cos(t),y+.9,z+radius*Math.sin(t)],.035);line([radius*Math.cos(t),y+.9,z+radius*Math.sin(t)],[radius*Math.cos(u),y+.9,z+radius*Math.sin(u)],.032);}}
 cyl(0,42.65,z,.10,.19,11.7,metal);line([0,48.5,z],[0,49.8,z],.045);line([-2.6,45.1,z],[2.6,45.1,z],.07);line([-1.8,46.8,z],[1.8,43.4,z],.06);line([0,41.7,z-2.3],[0,41.7,z+2.3],.055);
 for(const dx of [-1,1]){line([0,49.25,z],[dx*2.6,45.1,z],.017);line([0,48.4,z],[dx*2.18,36.9,z],.014);line([0,48.1,z],[0,37,z+dx*2.2],.014);}
 return group;
}
