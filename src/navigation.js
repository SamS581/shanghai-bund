export const bounds = Object.freeze({minX:-11,maxX:7,minZ:-180,maxZ:180});
export function walk(position, yaw, forward, side, dt, running=false){
  const length=Math.hypot(forward,side)||1;
  const step=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/Math.max(1,length);
  const x=position.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*step;
  const z=position.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*step;
  return {x:Math.max(bounds.minX,Math.min(bounds.maxX,x)),z:Math.max(bounds.minZ,Math.min(bounds.maxZ,z))};
}
