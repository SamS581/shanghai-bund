import assert from 'node:assert/strict';
import {measuredFlowerRelief,flowerLimits,flowerDeckHeight} from '../src/flowerWalk.js';
import relief from '../data/reconstruction/kartaview-wall-relief.json' with {type:'json'};
let min=Infinity,max=-Infinity,n=0;
for(let z=155;z<=179;z+=.1)for(let y=1.4;y<=3.9;y+=.05){
 const x=measuredFlowerRelief(z,y);assert(Number.isFinite(x)&&x>=-.241&&x<=.141);
 assert(measuredFlowerRelief(z,y,false)===0);min=Math.min(min,x);max=Math.max(max,x);n++;
}
assert(min<-.15&&max>.05);
assert(1.25-Math.abs(min)>1.0);
assert(relief.accepted&&relief.measuredCells>300);
assert(relief.reliefMedianResidualM<relief.flatMedianResidualM);
console.log({samples:n,min,max,walkClearance:1.25-Math.abs(min),heldoutPixels:relief.heldoutPixels,flatMedian:relief.flatMedianResidualM,reliefMedian:relief.reliefMedianResidualM});
