import * as THREE from 'three';
import {elevationStudy,waterfrontX,waterfrontHeight,railHeight} from './waterfrontElevation.js';
import {shoreline,promenade} from './geography.js';
import {assetUrl} from './assets.js';
// A single triangulated surface, shared with the camera-height function.
// The cross-section boundary stations coincide with the piecewise profile.
export function buildElevationTerrain(scene,material,westMaterial,wallMaterial,rows,wallMaps=null,night=false){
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
 // Three cross-section faces: stained lower wall, slightly sloping face
 // and projecting coping. Preserve crest/rail position and water elevation.
 const profile=[[-1.28,.20],[-.95,.20],[-.12,.02],[0,.04]];
 const wallMat=wallMaterial.clone();wallMat.side=THREE.DoubleSide;
 if(wallMaps){
  wallMat.map=wallMaps.day;wallMat.color.setHex(0xffffff);wallMat.normalMap=null;
  if(night){wallMat.map=wallMaps.night;wallMat.emissiveMap=wallMaps.night;wallMat.emissive.setHex(0xffffff);wallMat.emissiveIntensity=1.7;}
 }
 // Texture v=0 is the bottom (water line); v=1 is the coping.
 for(let k=0;k<profile.length-1;k++){
  const v=[],uv=[],ix=[];
  for(let i=0;i<zSamples.length;i++){
   const z=zSamples[i],crest=railHeight(z),x=shoreline(z)[0];
   const level=j=>j<=1?profile[j][0]:j===2?crest-.12:crest+.015;
   const y0=level(k),y1=level(k+1),v0=(y0+.95)/(crest+.965),v1=(y1+.95)/(crest+.965);
   v.push(x+profile[k][1],y0,z,x+profile[k+1][1],y1,z);
   uv.push(z/24,v0,z/24,v1);
   if(i){const n=i*2;ix.push(n-2,n-1,n,n-1,n+1,n);}
  }
  mesh(v,uv,ix,wallMat,'Waterfront retaining face '+k);
 }
 // Short segmented coping with joints cast into the wall. The gap pattern
 // is estimated from photographic repetition, not individual-asset mapping.
 const capGeo=new THREE.BoxGeometry(1,1,1),capMat=new THREE.MeshStandardMaterial({color:night?0x363638:0x85857b,roughness:.94});
 const span=3.1,segments=Math.ceil((elevationStudy.end-elevationStudy.begin)/span),cap=new THREE.InstancedMesh(capGeo,capMat,segments),dummy=new THREE.Object3D();
 for(let i=0;i<segments;i++){
  const z=elevationStudy.begin+(i+.5)*span,za=z-span/2,zb=Math.min(z+span/2,elevationStudy.end),x0=shoreline(za)[0],x1=shoreline(zb)[0],h=railHeight(z);
  dummy.position.set((x0+x1)/2+.10,h-.085,z);dummy.rotation.set(0,Math.atan2(x1-x0,zb-za),0);dummy.scale.set(.43,.18,Math.hypot(x1-x0,zb-za)-.018);dummy.updateMatrix();cap.setMatrixAt(i,dummy.matrix);
 }
 cap.name='Seawall coping joints';cap.receiveShadow=true;cap.computeBoundingSphere();scene.add(cap);
 return {bands:b.length-1,stations:zSamples.length,peak:3.4,middle:1.2,riverY:-.95,photographicWall:!!wallMaps,copingSegments:segments};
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

export async function loadSeawallMaterials(){
 const loader=new THREE.TextureLoader(),[day,night]=await Promise.all(['seawall-day-2016.webp','seawall-night-2026.webp'].map(n=>loader.loadAsync(assetUrl('materials/'+n))));
 for(const t of [day,night]){t.colorSpace=THREE.SRGBColorSpace;t.wrapS=THREE.MirroredRepeatWrapping;t.wrapT=THREE.ClampToEdgeWrapping;t.anisotropy=8;}
 return {day,night};
}
