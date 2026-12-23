import {promenade,walkLimits} from './geography.js';
// Approximate curb line, inferred from manually chosen base-contact rays
// in four calibrated 2015 promenade photographs. Map alignment remains
// approximate. Gaps in the model are estimates; no measured inventory.
export const planterLayout=Object.freeze({first:-155,last:285,period:20,segment:17.8,width:2.9,offset:8.0,bushSpacing:2.35});
export function planterEdge(z){const l=walkLimits(z),p=promenade(z);const min=p.roadEast+planterLayout.width+1,max=l.minX-1.15;if(min>max)return null;return z>=85?Math.max(min,Math.min(max,l.minX-1.45)):Math.max(min,Math.min(max,l.minX-4,p.walkWest-planterLayout.offset));}
export function planterBounds(z,buffer=0){
 const p=planterLayout;if(z<p.first-buffer||z>p.last+buffer)return null;
 const d=((z-p.first)%p.period+p.period)%p.period;if(d>p.segment+buffer&&d<p.period-buffer)return null;
 const e=planterEdge(z);if(e===null)return null;return [e-p.width-buffer,e+.25+buffer];
}
