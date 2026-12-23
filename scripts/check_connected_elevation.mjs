import assert from 'node:assert/strict';
import * as THREE from 'three';
import {connectedRailHeight as crest,connectedWaterfrontHeight as height,connectedCrestStations,waterfrontX,stairGates,stairRise} from '../src/waterfrontElevation.js';
import {connectedSectionX} from '../src/connectedWallProfile.js';
import {buildElevationTerrain} from '../src/elevationGeometry.js';
import {map,shoreline,plazaContains} from '../src/geography.js';
import {walkElevationPlaza} from '../src/elevationNavigation.js';
const scene=new THREE.Scene(),mat=new THREE.MeshBasicMaterial({side:THREE.DoubleSide});
const stats=buildElevationTerrain(scene,mat,mat,mat,map.shoreline,null,false,null,true);
assert(stats.connected&&stats.peak===4.1);scene.updateMatrixWorld(true);
const surfaces=scene.children.filter(o=>o.name.startsWith('Elevation section')||o.name==='Elevation stair tread');
const ray=new THREE.Raycaster(),dir=new THREE.Vector3(0,-1,0);
let maxError=0,edgeError=0,maxGrade=0,samples=0;
for(let z=-200;z<=290;z+=.75){
 assert(crest(z)>=2.94&&crest(z)<=4.100001);
 maxGrade=Math.max(maxGrade,Math.abs(crest(z+.1)-crest(z))/.1);
 for(let t=.027;t<.99;t+=.065){
  const x=connectedSectionX(t,z);ray.set(new THREE.Vector3(x,10,z),dir);
  const hit=ray.intersectObjects(surfaces)[0];assert(hit,JSON.stringify({x,z,t}));
  const error=Math.abs(hit.point.y-height(x,z));if(stairGates.some(g=>Math.abs(z-g.start)<1e-6||Math.abs(z-g.end)<1e-6)&&t>=.55&&t<.76)edgeError=Math.max(edgeError,error);else maxError=Math.max(maxError,error);samples++;
 }
}
assert(maxError<.08);assert(edgeError<=stairRise+.001);
let pos={x:shoreline(-200)[0]-6,z:-200},steps=0,maxStep=0;
while(pos.z<289.99&&steps<4000){
 const z=Math.min(290,pos.z+.23),targetX=shoreline(z)[0]-6,dx=targetX-pos.x,dz=z-pos.z,yaw=Math.atan2(-dx,-dz);
 const q=walkElevationPlaza(pos,yaw,1,0,Math.min(.05,Math.hypot(dx,dz)/5),true,true,true);
 maxStep=Math.max(maxStep,Math.abs(height(q.x,q.z)-height(pos.x,pos.z)));pos=q;steps++;
}
assert(pos.z>289.9,JSON.stringify(pos));
assert(maxStep<.05);assert(maxGrade<.007);
for(const g of stairGates)for(const sign of [1,-1]){
 const z=(g.start+g.end)/2,end=waterfrontX(sign===1?.83:.49,z);
 let p={x:waterfrontX(sign===1?.49:.83,z),z};
 for(let i=0;i<600&&sign*(end-p.x)>.1;i++)p=walkElevationPlaza(p,-sign*Math.PI/2,1,0,.05,true,true,true);
 assert(sign*(end-p.x)<.15);
}
console.log({samples,maxError,edgeError,maxGrade,maxStep,steps,end:pos,crestStations:connectedCrestStations.length,stairCrossings:4});
