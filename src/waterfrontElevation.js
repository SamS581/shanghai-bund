import {promenade,shoreline} from './geography.js';
// Local cross-section hypothesis around East Nanjing Road / Chen Yi Square.
// Relative levels come from post-2010 planning and field research (3.5, 4.7,
// 6.9 m); horizontal widths and longitudinal transition zones are inferred.
export const elevationStudy=Object.freeze({begin:-270,plateauBegin:-190,plateauEnd:-105,end:-25,middle:1.2,upper:3.4,breakpoints:[0,.16,.36,.55,.76,1],levels:[0,0,1.2,1.2,3.4,3.4]});
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
export const waterfrontWeight=z=>clamp(Math.min((z-elevationStudy.begin)/(elevationStudy.plateauBegin-elevationStudy.begin),(elevationStudy.end-z)/(elevationStudy.end-elevationStudy.plateauEnd)),0,1);
export function waterfrontFraction(x,z){const p=promenade(z);return (x-p.roadEast)/(shoreline(z)[0]-p.roadEast);}
export function waterfrontX(t,z){const p=promenade(z);return p.roadEast+(shoreline(z)[0]-p.roadEast)*t;}
export function waterfrontHeight(x,z){
 const {breakpoints:b,levels:h}=elevationStudy,t=clamp(waterfrontFraction(x,z),0,1);
 if(x<waterfrontX(0,z)||x>shoreline(z)[0]+.8)return 0;
 let i=1;while(i<b.length-1&&t>b[i])i++;
 return waterfrontWeight(z)*(h[i-1]+(h[i]-h[i-1])*(t-b[i-1])/(b[i]-b[i-1]));
}
export function railHeight(z){return 3.4*waterfrontWeight(z);}
