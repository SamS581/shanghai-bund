import assert from 'node:assert/strict';
import {roadsidePlanterPositions as p,roadsidePlanterBlocked,roadsidePlanterX} from '../src/roadsidePlanterLayout.js';
import {walkElevationPlaza} from '../src/elevationNavigation.js';
import {walkLimits,promenade,plazaContains} from '../src/geography.js';
let samples=0,blocked=0;
for(const {x,z} of p){
 assert(x-promenade(z).roadEast>2);
 assert(walkLimits(z).minX-x>2);
 assert(roadsidePlanterBlocked(x,z));
 let q={x:x-1.65,z};assert(plazaContains(q.x,q.z));
 for(let i=0;i<40;i++){q=walkElevationPlaza(q,-Math.PI/2,1,0,.05,true,true,true);samples++}
 assert(q.x<x-1.0);blocked++;
}
for(let z=163;z<=217;z+=.1)assert(!roadsidePlanterBlocked(walkLimits(z).maxX-1,z));
console.log({planters:p.length,samples,blocked,upperRouteClear:true});
