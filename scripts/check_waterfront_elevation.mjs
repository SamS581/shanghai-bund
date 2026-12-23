import assert from 'node:assert/strict';
import {elevationStudy as E,waterfrontHeight,waterfrontX,railHeight,gateAt,stairCount,stairRise,stairGates} from '../src/waterfrontElevation.js';
import {walkLimits,shoreline} from '../src/geography.js';
import {walk} from '../src/navigation.js';
let samples=0,maxGrade=0;
for(let z=-350;z<=290;z+=.25){
 const [w]=shoreline(z),l=walkLimits(z);
 assert(Math.abs(waterfrontHeight(w,z)-railHeight(z))<1e-7);
 for(let t=0;t<=1;t+=.025){const h=waterfrontHeight(waterfrontX(t,z),z);assert(Number.isFinite(h)&&h>=-1e-8&&h<=E.upper+1e-8);samples++;}
 if(z>=E.plateauBegin&&z<=E.plateauEnd){assert(Math.abs(waterfrontHeight(waterfrontX(.45,z),z)-1.2)<1e-7);assert(Math.abs(waterfrontHeight(waterfrontX(.9,z),z)-3.4)<1e-7);}
 maxGrade=Math.max(maxGrade,Math.abs(railHeight(z+.25)-railHeight(z))/.25);
 assert(l.maxX>=l.minX);
}
assert(maxGrade<=.043);
// Follow the middle of the mapped upper pedestrian corridor in 0.1 m samples.
let maxDelta=0,prev;
for(let z=-200;z<=290;z+=.1){
 const l=walkLimits(z),x=(l.minX+l.maxX)/2,h=waterfrontHeight(x,z);
 if(prev!==undefined)maxDelta=Math.max(maxDelta,Math.abs(h-prev));prev=h;
}
assert(maxDelta<.15);
console.log({samples,maxGrade,maxDelta,routeLength:490});
// Intersect the actual generated triangles against the same analytic ground
// height reference. Triangular interpolation of curved map cross-sections
// has small approximation error rather than a discontinuity at station seams.
import * as THREE from 'three';
import {buildElevationTerrain} from '../src/elevationGeometry.js';
import {map} from '../src/geography.js';
const scene=new THREE.Scene(),m=new THREE.MeshBasicMaterial({side:THREE.DoubleSide});
const stats=buildElevationTerrain(scene,m,m,m,map.shoreline,null,false,{grass:new THREE.Texture(),leaves:new THREE.Texture()});assert(stats.plantedRanges>0);
scene.updateMatrixWorld(true);
const ray=new THREE.Raycaster(),dir=new THREE.Vector3(0,-1,0),p0=new THREE.Vector3();
let meshSamples=0,maxGroundError=0,edgeSamples=0,maxEdgeError=0;
for(let z=-265;z<-30;z+=1.13)for(let t=.035;t<1;t+=.055){
 const x=waterfrontX(t,z);p0.set(x,12,z);ray.set(p0,dir);
 const hits=ray.intersectObjects(scene.children.filter(o=>o.name.startsWith('Elevation section')||o.name==='Elevation stair tread'));assert(hits.length>0);
 const err=Math.abs(hits[0].point.y-waterfrontHeight(x,z)),k=(t-.55)/(.76-.55)*stairCount;
 if(gateAt(z)&&k>=0&&k<=stairCount&&Math.abs(k-Math.round(k))<1e-5){maxEdgeError=Math.max(maxEdgeError,err);edgeSamples++;}
 else {maxGroundError=Math.max(maxGroundError,err);meshSamples++;}

}
assert(maxGroundError<.11);
assert(maxEdgeError<=stairRise+.001);console.log({meshSamples,maxGroundError,edgeSamples,maxEdgeError});

// Walk the two inferred cross-plaza stair paths in both directions.
import {walkElevationPlaza} from '../src/elevationNavigation.js';
let crossings=0,maxStep=0;
for(const g of stairGates)for(const dir of [1,-1]){
 const z=(g.start+g.end)/2,start=waterfrontX(dir===1?.49:.83,z),finish=waterfrontX(dir===1?.83:.49,z);
 let p={x:start,z};
 for(let i=0;i<600&&dir*(finish-p.x)>.1;i++){
  const q=walkElevationPlaza(p,dir===1?-Math.PI/2:Math.PI/2,1,0,.05,true,true);
  maxStep=Math.max(maxStep,Math.abs(waterfrontHeight(q.x,z)-waterfrontHeight(p.x,z)));p=q;
 }
 assert(dir*(finish-p.x)<.15,JSON.stringify({g,dir,p,finish}));
 crossings++;
 // Move toward the stone side divider; must stop before its edge.
 let q={x:waterfrontX(.64,z),z};
 for(let i=0;i<100;i++)q=walkElevationPlaza(q,0,1,0,.05,true,true);
 assert(q.z>=g.start+.45);
}
assert(maxStep<=stairRise+.005);
console.log({crossings,maxStep});

// Non-stair planted slope is not a walkable shortcut.
let q={x:waterfrontX(.54,-150),z:-150};
for(let i=0;i<50;i++)q=walkElevationPlaza(q,-Math.PI/2,1,0,.05,true,false);
assert(q.x<waterfrontX(.55,-150)+.001);
console.log({plantedRanges:stats.plantedRanges,blocked:true});
