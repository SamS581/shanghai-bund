import {walkLimits} from './geography.js';
export const bounds=Object.freeze({minZ:-200,maxZ:200});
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
