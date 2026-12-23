import * as THREE from 'three';
import {elevationStudy,waterfrontX,waterfrontHeight,railHeight} from './waterfrontElevation.js';
import {shoreline,promenade} from './geography.js';
// A single triangulated surface, shared with the camera-height function.
// The cross-section boundary stations coincide with the piecewise profile.
export function buildElevationTerrain(scene,material,westMaterial,wallMaterial,rows){
 const zSamples=[...new Set([...rows.map(r=>r[0]),...Array.from({length:301},(_,i)=>-450+i*3),...Object.values(elevationStudy).filter(x=>typeof x==='number'&&x<0)])].sort((a,b)=>a-b);
 const m=material.clone(),w=westMaterial.clone();w.color.setHex(0xc1c0b8);
 function mesh(points,uv,ix,mat,name){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(points,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();const o=new THREE.Mesh(g,mat);o.name=name;o.receiveShadow=true;scene.add(o);return o;}
 const b=elevationStudy.breakpoints;
 for(let k=0;k<b.length-1;k++){
  const v=[],uv=[],ix=[];
  for(let i=0;i<zSamples.length;i++){const z=zSamples[i],a=waterfrontX(b[k],z),c=waterfrontX(b[k+1],z);v.push(a,waterfrontHeight(a,z),z,c,waterfrontHeight(c,z),z);uv.push(a/3,z/3,c/3,z/3);if(i){const n=i*2;ix.push(n-2,n,n-1,n-1,n,n+1);}}
  mesh(v,uv,ix,k>=3?m:w,'Elevation section '+k);
 }
 // Retaining face follows the full raised crest down below the constant river
 // plane; it is not a new static water level.
 const v=[],uv=[],ix=[];
 for(let i=0;i<zSamples.length;i++){const z=zSamples[i],x=shoreline(z)[0]+.04,h=railHeight(z);v.push(x,-1.28,z,x,h+.015,z);uv.push(z/3,-.43,z/3,h/3);if(i){const n=i*2;ix.push(n-2,n-1,n,n-1,n+1,n);}}
 const wm=wallMaterial.clone();wm.side=THREE.DoubleSide;mesh(v,uv,ix,wm,'Continuous waterfront retaining face');
 return {bands:b.length-1,stations:zSamples.length,peak:3.4,middle:1.2,riverY:-.95};
}
// Keep generated props attached to the reconstructed surface without changing
// underlying geographic placements or architecture. Instanced objects are
// translated rigidly; large objects spanning a ramp remain an approximation.
export function raiseProps(objects,height=waterfrontHeight){
 const mx=new THREE.Matrix4(),p=new THREE.Vector3();
 for(const o of objects){
  if(o.isInstancedMesh){
   for(let i=0;i<o.count;i++){o.getMatrixAt(i,mx);p.setFromMatrixPosition(mx);mx.elements[13]+=height(p.x,p.z);o.setMatrixAt(i,mx);}
   o.instanceMatrix.needsUpdate=true;o.computeBoundingSphere();
  }else if(o.isMesh||o.isGroup||o.isSprite){o.position.y+=height(o.position.x,o.position.z);}
 }
}
