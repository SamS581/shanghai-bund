import {connectedSectionFraction,measuredWallWeight,isConnectedLowerStairs,connectedLowerStairCount,connectedLowerStairRise} from './connectedWallProfile.js';
import {promenade,shoreline} from './geography.js';
// Local cross-section hypothesis around East Nanjing Road / Chen Yi Square.
// Relative levels come from post-2010 planning and field research (3.5, 4.7,
// 6.9 m); horizontal widths and longitudinal transition zones are inferred.
export const elevationStudy=Object.freeze({begin:-270,plateauBegin:-190,plateauEnd:-105,end:-25,middle:1.2,upper:3.4,breakpoints:[0,.16,.36,.55,.76,1],levels:[0,0,1.2,1.2,3.4,3.4]});
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
// Two local, inferred connections through the landscaped belt. The survey
// confirms broad staircases on both sides of the square; their precise
// dimensions and locations are not available in the map.
export const stairGates=Object.freeze([{start:-177,end:-169},{start:-124,end:-116}]);
export const stairCount=14;
export const stairRise=(3.4-1.2)/stairCount;
export const gateAt=z=>stairGates.find(g=>z>=g.start&&z<=g.end);
export const isGateRamp=(t,z)=>!!gateAt(z)&&t>=.55&&t<.76;
export function accessPath(x,z,margin=0){const t=waterfrontFraction(x,z);return stairGates.some(g=>z>=g.start-margin&&z<=g.end+margin)&&t>=.47&&t<=.82;}
export const waterfrontWeight=z=>clamp(Math.min((z-elevationStudy.begin)/(elevationStudy.plateauBegin-elevationStudy.begin),(elevationStudy.end-z)/(elevationStudy.end-elevationStudy.plateauEnd)),0,1);
export function waterfrontFraction(x,z){const p=promenade(z);return (x-p.roadEast)/(shoreline(z)[0]-p.roadEast);}
export function waterfrontX(t,z){const p=promenade(z);return p.roadEast+(shoreline(z)[0]-p.roadEast)*t;}
export function waterfrontHeight(x,z,continuous=false){
 const {breakpoints:b,levels:h}=elevationStudy,t=clamp(waterfrontFraction(x,z),0,1);
 if(x<waterfrontX(0,z)||x>shoreline(z)[0]+.8)return 0;
 if(!continuous&&isGateRamp(t,z)){const k=Math.min(stairCount-1,Math.floor((t-.55)/(.76-.55)*stairCount+1e-9));return 1.2+k*stairRise;}
 let i=1;while(i<b.length-1&&t>b[i])i++;
 return waterfrontWeight(z)*(h[i-1]+(h[i]-h[i-1])*(t-b[i-1])/(b[i]-b[i-1]));
}
export function railHeight(z){return 3.4*waterfrontWeight(z);}

// Connected design hypothesis: preserve the northern 3.4 m research anchor
// and the southern 4.1 m conservative stereo-assisted crest. The remaining
// grades are interpolated, not surveyed. No changes to the geographic map.
// Extra approach stations outside the playable bounds join to the old scene.
export const connectedCrestStations=Object.freeze([[-340,0],[-230,3.4],[-105,3.4],[156.14559321854588,4.1],[177.88603410589653,4.1],[310,3.4],[420,0]].map(Object.freeze));
export function connectedRailHeight(z){
 const r=connectedCrestStations;if(z<=r[0][0]||z>=r.at(-1)[0])return 0;
 let i=1;while(z>r[i][0])i++;
 const [a,h]=r[i-1],[b,k]=r[i];return h+(k-h)*(z-a)/(b-a);
}
export function connectedWaterfrontHeight(x,z,continuous=false){
 const t=clamp(connectedSectionFraction(x,z),0,1);
 if(x<waterfrontX(0,z)||x>shoreline(z)[0]+.8)return 0;
 if(!continuous&&isConnectedLowerStairs(t,z))return Math.min(connectedLowerStairCount-1,Math.floor((t-.16)/(.36-.16)*connectedLowerStairCount+1e-9))*connectedLowerStairRise;
 if(!continuous&&isGateRamp(t,z))return 1.2+Math.min(stairCount-1,Math.floor((t-.55)/(.76-.55)*stairCount+1e-9))*stairRise;
 const b=elevationStudy.breakpoints,crest=connectedRailHeight(z),w=measuredWallWeight(z),middle=(1.2*crest/3.4)*(1-w)+.8*w,h=[0,0,middle,middle,crest,crest];
 let i=1;while(i<b.length-1&&t>b[i])i++;
 return h[i-1]+(h[i]-h[i-1])*(t-b[i-1])/(b[i]-b[i-1]);
}
