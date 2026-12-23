import {walkLimits} from './geography.js';
export const bounds=Object.freeze({minZ:-200,maxZ:200});
export function walk(position,yaw,forward,side,dt,running=false){
  const length=Math.hypot(forward,side)||1;
  const step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,length);
  const x=position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step;
  const z=Math.max(bounds.minZ,Math.min(bounds.maxZ,position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step));
  const {minX,maxX}=walkLimits(z);
  return {x:Math.max(minX,Math.min(maxX,x)),z};
}
