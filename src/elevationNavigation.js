import {plazaContains} from './geography.js';
import {bounds} from './navigation.js';
import {measuredWallBlocked,measuredWallWeight,connectedSectionFraction,ownerNorthWallWeight} from './connectedWallProfile.js';
import {roadsidePlanterBlocked} from './roadsidePlanterLayout.js';
import {planterBounds} from './planterLayout.js';
import {accessPath,gateAt,waterfrontFraction,waterfrontHeight,stairGates,elevationStudy,connectedWaterfrontHeight} from './waterfrontElevation.js';
function allowed(x,z,plants,connected){
 if(connected&&(roadsidePlanterBlocked(x,z)||measuredWallBlocked(x,z)))return false;
 if(connected&&measuredWallWeight(z)===1){const t=connectedSectionFraction(x,z);if(t>=.12&&t<.55)return true;}
 const fraction=waterfrontFraction(x,z);if(z>=elevationStudy.plateauBegin&&z<=elevationStudy.plateauEnd&&fraction>=.55&&fraction<.76&&!gateAt(z))return false;
 if(accessPath(x,z)){
  const g=gateAt(z),t=waterfrontFraction(x,z);
  // The divider edges are physical; stay in the central stair lane while
  // moving through the rise, exiting via the upper or lower end.
  if(t>=.55&&t<.76&&(z<g.start+.46||z>g.end-.46))return false;
  return true;
 }
 if(!plazaContains(x,z))return false;
 const b=plants&&!(connected&&Math.max(measuredWallWeight(z),ownerNorthWallWeight(z))>.7&&connectedSectionFraction(x,z)>.12&&connectedSectionFraction(x,z)<.82)?planterBounds(z,.55):null;
 return !b||x<b[0]||x>b[1];
}
export function walkElevationPlaza(p,yaw,f,s,dt,running=false,plants=true,connected=false){
 const heightAt=connected?connectedWaterfrontHeight:waterfrontHeight;
 const len=Math.max(1,Math.hypot(f,s)),d=Math.min(Math.max(dt,0),.05)*(running?5:2.1)/len;
 const z=Math.max(bounds.minZ,Math.min(bounds.maxZ,p.z+(-Math.cos(yaw)*f-Math.sin(yaw)*s)*d)),x=p.x+(-Math.sin(yaw)*f+Math.cos(yaw)*s)*d;
 const oldH=heightAt(p.x,p.z),valid=(a,b)=>{
  const oldGate=gateAt(p.z),t=waterfrontFraction(p.x,p.z),nextT=waterfrontFraction(a,b);
  if(oldGate&&t>=.55&&t<.76&&nextT>=.55&&nextT<.76&&(b<oldGate.start+.46||b>oldGate.end-.46))return false;
  return allowed(a,b,plants,connected)&&Math.abs(heightAt(a,b)-oldH)<=.21;
 };
 if(valid(x,z))return{x,z};if(valid(x,p.z))return{x,z:p.z};if(valid(p.x,z))return{x:p.x,z};return{x:p.x,z:p.z};
}
