import assert from 'node:assert/strict';
import {elevationStudy as E,waterfrontHeight,waterfrontX,railHeight} from '../src/waterfrontElevation.js';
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
buildElevationTerrain(scene,m,m,m,map.shoreline);
scene.updateMatrixWorld(true);
const ray=new THREE.Raycaster(),dir=new THREE.Vector3(0,-1,0),p0=new THREE.Vector3();
let meshSamples=0,maxGroundError=0;
for(let z=-265;z<-30;z+=1.13)for(let t=.035;t<1;t+=.055){
 const x=waterfrontX(t,z);p0.set(x,12,z);ray.set(p0,dir);
 const hits=ray.intersectObjects(scene.children.slice(0,5));assert(hits.length>0);
 maxGroundError=Math.max(maxGroundError,Math.abs(hits[0].point.y-waterfrontHeight(x,z)));meshSamples++;
}
assert(maxGroundError<.11);
console.log({meshSamples,maxGroundError});
