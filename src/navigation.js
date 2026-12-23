import {walkLimits,plazaContains,promenade} from './geography.js';
import {planterBounds} from './planterLayout.js';
export const bounds=Object.freeze({minZ:-200,maxZ:290});
export function walk(position,yaw,forward,side,dt,running=false){
  const length=Math.hypot(forward,side)||1;
  const step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,length);
  const x=position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step;
  const targetZ=Math.max(bounds.minZ,Math.min(bounds.maxZ,position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step));
  const old=walkLimits(position.z),nx=Math.max(old.minX,Math.min(old.maxX,x));
  function valid(z){const b=walkLimits(z);return nx>=b.minX&&nx<=b.maxX;}
  if(valid(targetZ))return {x:nx,z:targetZ};
  // Stop at the edge of a narrowing instead of teleporting laterally around an island.
  let a=0,b=1;
  for(let i=0;i<12;i++){const t=(a+b)/2,z=position.z+(targetZ-position.z)*t;if(valid(z))a=t;else b=t}
  return {x:nx,z:position.z+(targetZ-position.z)*a};
}

// No lateral snapping: each short step stays within a valid pedestrian interval.
export function walkPlaza(position,yaw,forward,side,dt,running=false,photoPlanters=false){
 const len=Math.hypot(forward,side)||1,step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,len);
 const target={x:position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step,z:Math.max(bounds.minZ,Math.min(bounds.maxZ,position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step))};
 const valid=(x,z)=>{if(!plazaContains(x,z))return false;const b=photoPlanters?planterBounds(z,.55):null;return !b||x<b[0]||x>b[1];};
 if(valid(target.x,target.z))return target;
 // Permit wall sliding but never cross a hole or jump between intervals.
 if(valid(target.x,position.z))return {x:target.x,z:position.z};
 if(valid(position.x,target.z))return {x:position.x,z:target.z};
 return {x:position.x,z:position.z};
}

// Small modeled sidewalk immediately outside the Customs House portico.
// The frontage derives from the mapped east wall; this is not a surveyed
// public-access path. Keep the user outside building/road geometry.
export function customsLimits(z,extended=false){return {minX:extended&&z>130?-48:-54.9+(z-118.9)*.115+3.15,maxX:promenade(z).roadWest-1.1};}
export function walkCustoms(position,yaw,forward,side,dt,running=false,extended=false){
 const len=Math.hypot(forward,side)||1,step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,len);
 const z=Math.max(108,Math.min(extended?145:130,position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step));
 const b=customsLimits(z,extended),x=Math.max(b.minX,Math.min(b.maxX,position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step));
 return {x,z};
}

// Approximate public sidewalk near the northern HSBC lion pedestal.
// Keep the camera outside the building and pedestal and away from traffic.
export function lionLimits(z){return {minX:-48.17+(z-149.61)*.1252+5.5,maxX:promenade(z).roadWest-1.0};}
export function walkLion(position,yaw,forward,side,dt,running=false,south=false){
 const len=Math.hypot(forward,side)||1,step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,len);
 const z=Math.max(south?194:172,Math.min(south?212:190,position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step)),b=lionLimits(z);
 return {x:Math.max(b.minX,Math.min(b.maxX,position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step)),z};
}
