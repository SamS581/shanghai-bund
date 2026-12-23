import assert from 'node:assert/strict';
import {ownerNorthWallBounds as b,ownerNorthWallWeight,connectedSectionX,connectedSectionFraction,measuredWallBlocked} from '../src/connectedWallProfile.js';
import {connectedWaterfrontHeight,railHeight,connectedRailHeight,stairGates} from '../src/waterfrontElevation.js';
import {walkElevationPlaza} from '../src/elevationNavigation.js';
import {walkLimits,shoreline} from '../src/geography.js';
let samples=0,maxInverseError=0;
for(let z=b.minZ;z<=b.maxZ;z+=.1){
 const a=connectedSectionX(.55,z),c=connectedSectionX(.76,z);assert(Math.abs(c-a-.38)<1e-6);assert(ownerNorthWallWeight(z)===1);
 assert(Math.abs(connectedWaterfrontHeight(a,z)-1.2)<1e-6);assert(Math.abs(connectedWaterfrontHeight(c,z)-3.4)<1e-6);
 assert(measuredWallBlocked((a+c)/2,z));assert(!measuredWallBlocked(shoreline(z)[0]-5,z));
 for(let t=.01;t<1;t+=.025){maxInverseError=Math.max(maxInverseError,Math.abs(connectedSectionFraction(connectedSectionX(t,z),z)-t));samples++}
}
assert(maxInverseError<1e-7);
for(const g of stairGates)for(const sign of [-1,1]){
 const z=(g.start+g.end)/2,start=connectedSectionX(sign===1?.49:.83,z),end=connectedSectionX(sign===1?.83:.49,z);let p={x:start,z};
 for(let i=0;i<600&&sign*(end-p.x)>.1;i++)p=walkElevationPlaza(p,-sign*Math.PI/2,1,0,.05,true,true,true);
 assert(sign*(end-p.x)<.15);
}
console.log({samples,maxInverseError,northStairCrossings:4,wallLength:b.maxZ-b.minZ,upperRouteClear:true});
