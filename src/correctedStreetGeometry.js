import * as THREE from 'three';
import {buildVideoWalkGeometry} from './videoWalkGeometry.js';
import old from '../data/reconstruction/extended-walk-dense.json' with {type:'json'};
import south from '../data/reconstruction/south-walk-dense.json' with {type:'json'};
import track from '../data/reconstruction/corrected-street-track.json' with {type:'json'};
const reg=track.registration,theta=THREE.MathUtils.degToRad(reg.yawCorrectionDegrees),scale=reg.scaleCorrection,axis=new THREE.Vector3(0,1,0),anchor=new THREE.Vector3(...reg.anchor);
function point(p){return new THREE.Vector3(...p).sub(anchor).applyAxisAngle(axis,theta).multiplyScalar(scale).add(anchor).toArray();}
function direction(p){return new THREE.Vector3(...p).applyAxisAngle(axis,theta).toArray();}
export async function buildCorrectedStreetGeometry(scene,localOverlap=false){
 const pre=await buildVideoWalkGeometry(scene,false,true,old),post=await buildVideoWalkGeometry(scene,false,true,south);
 const offset=anchor.clone().sub(anchor.clone().applyAxisAngle(axis,theta).multiplyScalar(scale));
 for(const m of pre.meshes){m.rotation.y=theta;m.scale.setScalar(scale);m.position.copy(offset);m.updateMatrixWorld(true);}
 const views=old.views.map(v=>({...v,frame:'B'+v.frame,camera:point(v.camera),forward:direction(v.forward),up:direction(v.up)})).concat(south.views.map(v=>({...v,frame:'C'+v.frame})));
 const meshes=pre.meshes.concat(post.meshes);let extraTriangles=0;
 if(localOverlap){const {default:local}=await import('../data/reconstruction/local-overlap-dense.json',{with:{type:'json'}});const extra=await buildVideoWalkGeometry(scene,false,true,local);meshes.push(...extra.meshes);views.push(...local.views.map(v=>({...v,frame:'C'+v.frame})));extraTriangles=extra.triangles;}
 for(const m of meshes){m.material.polygonOffset=true;m.material.polygonOffsetFactor=-1;m.material.polygonOffsetUnits=-1;}
 return {views,meshes,triangles:pre.triangles+post.triangles+extraTriangles,newTriangles:post.triangles,extraTriangles};
}
