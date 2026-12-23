import * as THREE from 'three';
import {elevationStudy,waterfrontX,waterfrontHeight,railHeight,stairGates,stairCount,stairRise,gateAt,connectedRailHeight,connectedWaterfrontHeight,connectedCrestStations} from './waterfrontElevation.js';
import {connectedSectionX,measuredWallBounds,ownerNorthWallBounds,ownerNorthWallWeight,isConnectedLowerStairs,connectedLowerStairCount,connectedLowerStairRise} from './connectedWallProfile.js';
import {shoreline,promenade} from './geography.js';
import {assetUrl} from './assets.js';
// A single triangulated surface, shared with the camera-height function.
// The cross-section boundary stations coincide with the piecewise profile.
export function buildElevationTerrain(scene,material,westMaterial,wallMaterial,rows,wallMaps=null,night=false,landscapeMaps=null,connected=false){
 const heightAt=connected?connectedWaterfrontHeight:waterfrontHeight,crestAt=connected?connectedRailHeight:railHeight,xAt=connected?connectedSectionX:waterfrontX;
 const begin=connected?connectedCrestStations[0][0]:elevationStudy.begin,end=connected?connectedCrestStations.at(-1)[0]:elevationStudy.end;
 const zSamples=[...new Set([...rows.map(r=>r[0]),...Array.from({length:301},(_,i)=>-450+i*3),...Object.values(elevationStudy).filter(x=>typeof x==='number'&&x<0),...stairGates.flatMap(g=>[g.start,g.end]),...(connected?[...connectedCrestStations.map(r=>r[0]),...Array.from({length:281},(_,i)=>135+i*.25),...Array.from({length:145},(_,i)=>-161+i*.25),ownerNorthWallBounds.minZ,ownerNorthWallBounds.maxZ,measuredWallBounds.minZ,measuredWallBounds.maxZ,measuredWallBounds.minZ-measuredWallBounds.transitionM,measuredWallBounds.maxZ+measuredWallBounds.transitionM]:[])])].sort((a,b)=>a-b);
 const m=material.clone(),w=westMaterial.clone();w.color.setHex(0xc1c0b8);
 function mesh(points,uv,ix,mat,name){const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(points,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();const o=new THREE.Mesh(g,mat);o.name=name;o.receiveShadow=true;scene.add(o);return o;}
 const b=elevationStudy.breakpoints;
 const topMat=material.clone();topMat.color.setHex(0xbfc1bd);
 const riserMat=new THREE.MeshStandardMaterial({color:0x777874,roughness:.92});
 const planted=new THREE.MeshStandardMaterial({map:landscapeMaps?.grass??null,color:0x85936d,roughness:.98,emissive:night?0x263324:0,emissiveIntensity:night?.12:0});
 if(landscapeMaps){planted.color.setHex(0xffffff);}
 const plantRanges=[];
 const northWallMat=new THREE.MeshStandardMaterial({map:landscapeMaps?.ownerWall??null,color:0xffffff,roughness:.94,side:THREE.DoubleSide,emissive:night?0x24241f:0,emissiveIntensity:night?.14:0});
 let ownerWallSections=0;
 for(let k=0;k<b.length-1;k++){
  const v=[],uv=[],ix=[],pv=[],pu=[],pi=[],nv=[],nu=[],ni=[];
  // Main ramp occupies the same underlying cross-section except for the
  // two explicit stairs. Each triangle station matches the analytical floor.
  for(let i=0;i<zSamples.length-1;i++){
   const z0=zSamples[i],z1=zSamples[i+1];if(k===3&&gateAt((z0+z1)/2))continue;
   if(connected&&k===1&&isConnectedLowerStairs(.25,(z0+z1)/2))continue;
   const ownerZone=connected&&!!landscapeMaps?.ownerWall&&k===3&&ownerNorthWallWeight((z0+z1)/2)>.75;
   const plantedZone=!ownerZone&&!!landscapeMaps&&k===3&&z0>=elevationStudy.plateauBegin&&z1<=elevationStudy.plateauEnd;const vv=ownerZone?nv:plantedZone?pv:v,uu=ownerZone?nu:plantedZone?pu:uv,ii=ownerZone?ni:plantedZone?pi:ix;const n=vv.length/3;
   if(ownerZone)ownerWallSections++;
   if(plantedZone)plantRanges.push([z0,z1]);
   for(const z of [z0,z1]){const a=xAt(b[k],z),c=xAt(b[k+1],z);vv.push(a,heightAt(a,z,true),z,c,heightAt(c,z,true),z);if(ownerZone)uu.push(z/7,0,z/7,1);else uu.push(a/3,z/3,c/3,z/3);}
   ii.push(n,n+2,n+1,n+1,n+2,n+3);
  }
  mesh(v,uv,ix,k>=3?m:w,'Elevation section '+k);if(pv.length)mesh(pv,pu,pi,planted,'Elevation section planted slope');if(nv.length)mesh(nv,nu,ni,northWallMat,'Elevation section owner 2025 floral wall');
 }
 const t0=.55,t1=.76;
 for(const gate of stairGates){
  const z=zSamples.filter(z=>z>=gate.start&&z<=gate.end);
  for(let k=0;k<stairCount;k++){
   const a=t0+(t1-t0)*k/stairCount,c=t0+(t1-t0)*(k+1)/stairCount,base=1.2+k*stairRise,v=[],uv=[],ix=[],rv=[],ru=[],ri=[];
   for(let i=0;i<z.length;i++){
    const zz=z[i],x=waterfrontX(a,zz),y=waterfrontX(c,zz);
    v.push(x,base,zz,y,base,zz);uv.push(x/1.6,zz/1.6,y/1.6,zz/1.6);rv.push(y,base,zz,y,base+stairRise,zz);ru.push(zz/2,0,zz/2,stairRise/2);
    if(i){const n=i*2;ix.push(n-2,n,n-1,n-1,n,n+1);ri.push(n-2,n-1,n,n-1,n+1,n);}
   }
   mesh(v,uv,ix,topMat,'Elevation stair tread');
   const rm=riserMat.clone();rm.side=THREE.DoubleSide;mesh(rv,ru,ri,rm,'Elevation stair riser');
  }
  // Two thin stone dividers define the stair opening and cover the tiny
  // saw-tooth side transition. Their width is estimated.
  for(const zz of [gate.start,gate.end]){
   const a=waterfrontX(t0,zz),c=waterfrontX(t1,zz),pts=[a,1.2,zz-.14,c,3.4,zz-.14,c,3.65,zz-.14,a,1.45,zz-.14,a,1.2,zz+.14,c,3.4,zz+.14,c,3.65,zz+.14,a,1.45,zz+.14],ix=[0,1,2,0,2,3,4,6,5,4,7,6,0,4,5,0,5,1,3,2,6,3,6,7,1,5,6,1,6,2,0,3,7,0,7,4],uv=Array(16).fill(0);
   const mat=riserMat.clone();mat.side=THREE.DoubleSide;mesh(pts,uv,ix,mat,'Elevation stair side divider');
  }
 }

 // Local broad granular stairs at the base of the measured wall. These are
 // photo-informed authored dimensions, not stereo-measured treads.
 if(connected){
  const z=zSamples.filter(z=>z>=measuredWallBounds.minZ&&z<=measuredWallBounds.maxZ);
  for(let k=0;k<connectedLowerStairCount;k++){
   const a=.16+.20*k/connectedLowerStairCount,c=.16+.20*(k+1)/connectedLowerStairCount,base=k*connectedLowerStairRise,v=[],uv=[],ix=[],rv=[],ru=[],ri=[];
   for(let i=0;i<z.length;i++){
    const zz=z[i],x=xAt(a,zz),y=xAt(c,zz);
    v.push(x,base,zz,y,base,zz);uv.push(x/1.6,zz/1.6,y/1.6,zz/1.6);rv.push(y,base,zz,y,base+connectedLowerStairRise,zz);ru.push(zz/2,0,zz/2,connectedLowerStairRise/2);
    if(i){const n=i*2;ix.push(n-2,n,n-1,n-1,n,n+1);ri.push(n-2,n-1,n,n-1,n+1,n);}
   }
   mesh(v,uv,ix,topMat,'Elevation stair tread');
   const rm=riserMat.clone();rm.side=THREE.DoubleSide;mesh(rv,ru,ri,rm,'Elevation stair riser');
  }
 }
 // Photograph-informed dense hedge lines on the planted band. Keep
 // each stair opening uncovered. Individual shrubs are authored.
 if(landscapeMaps){
  const leaf=new THREE.MeshStandardMaterial({color:0x52633c,roughness:.96,emissive:night?0x29351e:0,emissiveIntensity:night?.11:0});
  const geo=new THREE.IcosahedronGeometry(1,2),items=[];
  for(const [za,zb] of plantRanges){
   for(let z=za+.48;z<zb-.25;z+=.82){if(stairGates.some(g=>z>=g.start-.45&&z<=g.end+.45))continue;
    for(const t of [.60,.70,.744]){const x=waterfrontX(t,z),h=heightAt(x,z);items.push([x,h+.22,z,.52+.10*Math.sin(z*2),.44,.52]);}
   }
  }
  const o=new THREE.Object3D(),g=new THREE.InstancedMesh(geo,leaf,items.length);items.forEach(([x,y,z,a,b,c],i)=>{o.position.set(x,y,z);o.scale.set(a*.72,b*.72,c*.72);o.rotation.y=i*.87;o.updateMatrix();g.setMatrixAt(i,o.matrix)});g.computeBoundingSphere();g.receiveShadow=true;g.castShadow=true;g.name='Planted terrace shrub cores';scene.add(g);
  if(landscapeMaps.cards){
   const cardMat=new THREE.MeshStandardMaterial({map:landscapeMaps.cards,alphaTest:.4,side:THREE.DoubleSide,color:0x9eb78a,roughness:.94,emissive:night?0x243620:0,emissiveIntensity:night?.09:0});
   const leaves=new THREE.InstancedMesh(new THREE.PlaneGeometry(1,1),cardMat,items.length*26);let seed=1141,index=0;const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
   for(const [x,y,z,a,b,c] of items)for(let j=0;j<26;j++){
    const az=rand()*Math.PI*2,el=rand()*Math.PI*.9,rr=.75+.22*rand();
    o.position.set(x+a*Math.sin(el)*Math.cos(az)*rr,y+b*Math.cos(el)*rr,z+c*Math.sin(el)*Math.sin(az)*rr);
    o.rotation.set((rand()-.5)*2,rand()*Math.PI*2,(rand()-.5)*2);o.scale.set(.16+rand()*.17,.15+rand()*.16,1);o.updateMatrix();leaves.setMatrixAt(index++,o.matrix);
   }
   leaves.computeBoundingSphere();leaves.receiveShadow=true;leaves.castShadow=true;leaves.name='Planted terrace leaf cards';scene.add(leaves);
  }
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
   const z=zSamples[i],crest=crestAt(z),x=shoreline(z)[0];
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
 const span=3.1,segments=Math.ceil((end-begin)/span),cap=new THREE.InstancedMesh(capGeo,capMat,segments),dummy=new THREE.Object3D();
 for(let i=0;i<segments;i++){
  const za=begin+i*span,zb=Math.min(za+span,end),z=(za+zb)/2,x0=shoreline(za)[0],x1=shoreline(zb)[0],h=crestAt(z);
  dummy.position.set((x0+x1)/2+.10,h-.085,z);dummy.rotation.set(0,Math.atan2(x1-x0,zb-za),0);dummy.scale.set(.43,.18,Math.hypot(x1-x0,zb-za)-.018);dummy.updateMatrix();cap.setMatrixAt(i,dummy.matrix);
 }
 cap.name='Seawall coping joints';cap.receiveShadow=true;cap.computeBoundingSphere();scene.add(cap);
 return {bands:b.length-1,stations:zSamples.length,peak:connected?4.1:3.4,middle:1.2,connected,crestStations:connected?connectedCrestStations:null,riverY:-.95,photographicWall:!!wallMaps,copingSegments:segments,stairGates:stairGates.length,stairTreads:stairGates.length*stairCount+(connected?connectedLowerStairCount:0),plantedRanges:plantRanges.length,ownerWallSections};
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

export async function loadElevationLandscape(){
 const loader=new THREE.TextureLoader(),[grass,leaves,cards,ownerWall]=await Promise.all(['planter-grass-2015.webp','planter-leaves-2015.webp','tree_leaf_card.webp','owner-north-flowerwall-2025.webp'].map(n=>loader.loadAsync(assetUrl('materials/'+n))));
 for(const t of [grass,leaves]){t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;}
 cards.colorSpace=THREE.SRGBColorSpace;cards.anisotropy=8;ownerWall.colorSpace=THREE.SRGBColorSpace;ownerWall.wrapS=THREE.MirroredRepeatWrapping;ownerWall.anisotropy=8;return {grass,leaves,cards,ownerWall};
}
