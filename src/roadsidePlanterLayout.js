import {promenade,walkLimits} from './geography.js';
import survey from '../data/reconstruction/kartaview-roadside-planters.json' with {type:'json'};
export const roadsidePlanterLayout=survey.model;
const M=roadsidePlanterLayout;
// A smooth centerline interpolates the ray-intersection offset priors. The
// geographic uncertainty is several metres; this is not a mapped inventory.
const offsets=[[163,5.4],[179,5.4],[190,7.25],[206,7.9],[218,6.9]];
export function roadsidePlanterX(z){
 let i=1;while(i<offsets.length-1&&z>offsets[i][0])i++;
 const [a,h]=offsets[i-1],[b,k]=offsets[i],t=Math.max(0,Math.min(1,(z-a)/(b-a)));
 return Math.min(promenade(z).roadEast+h+(k-h)*t,walkLimits(z).minX-3);
}
export const roadsidePlanterPositions=Object.freeze(Array.from({length:Math.floor((M.endZ-M.startZ)/M.periodM)+1},(_,i)=>M.startZ+i*M.periodM).map(z=>({x:roadsidePlanterX(z),z})));
export function roadsidePlanterBlocked(x,z,margin=.35){
 // The chain line is continuous within this observed section. Access is
 // available at either end; the upper route and lower plaza stay clear.
 if(z<M.startZ-margin||z>roadsidePlanterPositions.at(-1).z+margin)return false;
 return Math.abs(x-roadsidePlanterX(z))<M.widthM*.66+margin;
}
