import assert from 'node:assert/strict';
import {connectedSectionX,connectedSectionFraction,measuredWallBounds,measuredWallCenter,measuredWallBlocked,measuredWallWeight} from '../src/connectedWallProfile.js';
import {connectedWaterfrontHeight,connectedRailHeight} from '../src/waterfrontElevation.js';
import {walkElevationPlaza} from '../src/elevationNavigation.js';
import {shoreline} from '../src/geography.js';
const b=measuredWallBounds;let samples=0,maxPositionError=0,maxInverseError=0;
for(let z=b.minZ;z<b.maxZ;z+=.1){
 const a=connectedSectionX(.55,z),c=connectedSectionX(.76,z);
 maxPositionError=Math.max(maxPositionError,Math.abs((a+c)/2-measuredWallCenter(z)));
 assert(Math.abs(connectedWaterfrontHeight(a,z)-.8)<1e-6);
 assert(Math.abs(connectedWaterfrontHeight(c,z)-4.1)<1e-6);
 assert(c-a<.361&&c-a>.359);
 assert(measuredWallBlocked((a+c)/2,z));
 assert(!measuredWallBlocked(shoreline(z)[0]-5,z));
 for(let t=.005;t<1;t+=.02){const x=connectedSectionX(t,z);maxInverseError=Math.max(maxInverseError,Math.abs(connectedSectionFraction(x,z)-t));samples++}
 let p={x:a-1.0,z};for(let i=0;i<30;i++)p=walkElevationPlaza(p,-Math.PI/2,1,0,.05,true,false,true);
 assert(p.x<=a-.54);
}
assert(maxPositionError<1e-7);assert(maxInverseError<1e-7);
let lowerCrossings=0,maxRise=0;
for(const sign of [-1,1]){
 const z=(b.minZ+b.maxZ)/2,start=connectedSectionX(sign===1?.145:.44,z),end=connectedSectionX(sign===1?.44:.145,z);let p={x:start,z};
 for(let i=0;i<250&&sign*(end-p.x)>.09;i++){const q=walkElevationPlaza(p,-sign*Math.PI/2,1,0,.05,true,false,true);maxRise=Math.max(maxRise,Math.abs(connectedWaterfrontHeight(q.x,z)-connectedWaterfrontHeight(p.x,z)));p=q;}
 assert(sign*(end-p.x)<.1,JSON.stringify({sign,p,end}));lowerCrossings++;
}
assert(maxRise<=.161);
console.log({lowerCrossings,maxRise,samples,maxPositionError,maxInverseError,wallLength:b.maxZ-b.minZ});
