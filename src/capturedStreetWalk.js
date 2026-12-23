import * as THREE from 'three';
import track from '../data/reconstruction/corrected-street-track.json' with {type:'json'};
const points=track.views.map(v=>new THREE.Vector3(...v.camera));
function closest(x,z){let best=null;for(let i=0;i<points.length-1;i++){const a=points[i],b=points[i+1],dx=b.x-a.x,dz=b.z-a.z,den=dx*dx+dz*dz;if(den<1e-5)continue;const t=THREE.MathUtils.clamp(((x-a.x)*dx+(z-a.z)*dz)/den,0,1),px=a.x+t*dx,pz=a.z+t*dz,d=Math.hypot(x-px,z-pz);if(!best||d<best.distance)best={x:px,z:pz,y:a.y+(b.y-a.y)*t,distance:d,index:i};}return best;}
export function walkCaptured(pos,yaw,forward,side,dt,running=false){
 const speed=(running?5:2.1)*Math.max(0,Math.min(dt,.05))/Math.max(1,Math.hypot(forward,side));let x=pos.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*speed,z=pos.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*speed;
 const c=closest(x,z),radius=1.25;
 if(c.distance>radius){x=c.x+(x-c.x)*radius/c.distance;z=c.z+(z-c.z)*radius/c.distance;}
 return {x,z,y:c.y};
}
export const capturedPathStats={length:track.extended_path_length_m,views:track.views.length};
export function pathDistance(x,z){return closest(x,z).distance}
