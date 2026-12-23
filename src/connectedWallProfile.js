import {shoreline,promenade} from './geography.js';
import wall from '../data/reconstruction/kartaview-wall-fit.json' with {type:'json'};
export const measuredWallBounds=Object.freeze({minZ:wall.rectification.zMin,maxZ:wall.rectification.zMax,transitionM:12});
export function measuredWallWeight(z){const {minZ,maxZ,transitionM}=measuredWallBounds;return Math.max(0,Math.min(1,(z-minZ+transitionM)/transitionM,(maxZ+transitionM-z)/transitionM));}
export const ownerNorthWallBounds=Object.freeze({minZ:-155,maxZ:-131,transitionM:5});
export function ownerNorthWallWeight(z){const b=ownerNorthWallBounds;return Math.max(0,Math.min(1,(z-b.minZ+b.transitionM)/b.transitionM,(b.maxZ+b.transitionM-z)/b.transitionM));}
export function measuredWallCenter(z){return wall.plane.slope*z+wall.plane.intercept;}
export const connectedSectionBreakpoints=Object.freeze([0,.16,.36,.55,.76,1]);
// The cross-section is parameterized by normalized internal landmarks rather
// than fixed x fractions. In the measured area the landscaped bank becomes
// a nearly vertical retaining wall around the fitted geographic surface.
export function connectedSectionX(t,z){
 const p=promenade(z),bank=shoreline(z)[0],width=bank-p.roadEast;
 const b=connectedSectionBreakpoints,w=measuredWallWeight(z),center=measuredWallCenter(z),base=p.roadEast+width*.55,top=p.roadEast+width*.76;
 const n=ownerNorthWallWeight(z),northCenter=p.walkWest-.4;
 const L=(base*(1-w)+(center-.18)*w)*(1-n)+(northCenter-.19)*n,R=(top*(1-w)+(center+.18)*w)*(1-n)+(northCenter+.19)*n;
 const x=[p.roadEast,(p.roadEast+.16*width)*(1-w)+(center-5.0)*w,(p.roadEast+.36*width)*(1-w)+(center-2.0)*w,L,R,bank];
 let i=1;while(i<b.length-1&&t>b[i])i++;
 return x[i-1]+(x[i]-x[i-1])*(t-b[i-1])/(b[i]-b[i-1]);
}
export function connectedSectionFraction(x,z){
 const b=connectedSectionBreakpoints;let i=1;while(i<b.length-1&&x>connectedSectionX(b[i],z))i++;
 const a=connectedSectionX(b[i-1],z),c=connectedSectionX(b[i],z);
 return b[i-1]+(b[i]-b[i-1])*(x-a)/(c-a);
}
export function measuredWallBlocked(x,z,margin=.55){
 const w=Math.max(measuredWallWeight(z),ownerNorthWallWeight(z));if(w<.6)return false;
 return x>=connectedSectionX(.55,z)-margin&&x<=connectedSectionX(.76,z)+margin;
}

// The source shows broad low steps just in front of the planted wall. Exact
// treads failed sparse cross-pair validation: model 5 estimated 16 cm rises.
export const connectedLowerStairCount=5;
export const connectedLowerStairRise=.16;
export function isConnectedLowerStairs(t,z){return z>=measuredWallBounds.minZ&&z<=measuredWallBounds.maxZ&&t>=.16&&t<.36;}
