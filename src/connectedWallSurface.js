import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {measuredWallBounds,connectedSectionX} from './connectedWallProfile.js';
import {connectedWaterfrontHeight,connectedRailHeight} from './waterfrontElevation.js';
import {measuredFlowerRelief} from './flowerWalk.js';
// The same 2017 surface used by the separate close-up, now physically
// integrated at the connected promenade's steep wall. The lower few pixels
// are below the estimated middle-tier elevation and are therefore clipped.
export async function buildConnectedWallSurface(scene,night=false){
 const {minZ,maxZ}=measuredWallBounds,NX=96,NY=32,ps=[],uv=[],ix=[];
 const loader=new THREE.TextureLoader();const [t,leafMap,leafCore,stoneMap]=await Promise.all(['kartaview-wall-composite.webp','tree_leaf_card.webp','planter-leaves-2015.webp','planter-stone-2015.webp'].map(n=>loader.loadAsync(assetUrl('materials/'+n))));
 for(const a of [leafMap,leafCore,stoneMap]){a.colorSpace=THREE.SRGBColorSpace;a.anisotropy=8;}
 t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;
 for(let i=0;i<=NX;i++)for(let j=0;j<=NY;j++){
  const z=minZ+(maxZ-minZ)*i/NX,q=j/NY,lo=connectedSectionX(.55,z),hi=connectedSectionX(.76,z),x=lo+(hi-lo)*q,y=connectedWaterfrontHeight(x,z,true);
  ps.push(x-.035+Math.min(0,measuredFlowerRelief(z,y,true))*.6,y,z);uv.push(i/NX,Math.max(0,Math.min(1,(y-.14)/(4.1-.14))));
  if(i&&j){const n=i*(NY+1)+j,b=n-1,c=n-(NY+1),d=c-1;ix.push(d,c,b,b,c,n);}
 }
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(ps,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ix);geo.computeVertexNormals();
 const mat=new THREE.MeshStandardMaterial({map:t,side:THREE.DoubleSide,roughness:.94,transparent:true,depthWrite:false,alphaTest:.03,emissiveMap:t,emissive:0xffffff,emissiveIntensity:night?.075:.11});
 const m=new THREE.Mesh(geo,mat);m.name='Connected measured KartaView wall';m.receiveShadow=true;m.renderOrder=2;scene.add(m);
 // The 2017 source clearly shows dark ornamental planting above the wall.
 // Crown vegetation and coping dimensions are photo-informed estimates.
 const stone=new THREE.MeshStandardMaterial({map:stoneMap,color:0xb7b5a7,roughness:.91});
 const caps=[],cores=[],leaves=[];let rng=2017051;const rand=()=>((rng=(Math.imul(rng,1664525)+1013904223)>>>0)/4294967296);
 const d=new THREE.Object3D(),put=(a,x,y,z,sx,sy,sz,rx=0,ry=0,rz=0)=>{d.position.set(x,y,z);d.rotation.set(rx,ry,rz);d.scale.set(sx,sy,sz);d.updateMatrix();a.push(d.matrix.clone());};
 for(let z=minZ+.5;z<maxZ-.3;z+=1){
  const x=connectedSectionX(.76,z),h=connectedRailHeight(z);
  put(caps,x+.06,h-.035,z,.52,.12,1.02,0,Math.atan2(connectedSectionX(.76,z+.5)-connectedSectionX(.76,z-.5),1));
  const cx=x+.72,cy=h+.29;
  put(cores,cx,cy,z,.98,.59,.91);
  for(let i=0;i<52;i++){
   const a=rand()*Math.PI*2,r=Math.sqrt(rand())*.72;
   put(leaves,cx+Math.cos(a)*r,cy+.08+rand()*.46,z+Math.sin(a)*r,.21+rand()*.28,.18+rand()*.26,1,(rand()-.5)*2,rand()*Math.PI*2,(rand()-.5)*2);
  }
 }
 const batch=(g,mat,arr,name)=>{const o=new THREE.InstancedMesh(g,mat,arr.length);o.name=name;arr.forEach((mx,i)=>o.setMatrixAt(i,mx));o.computeBoundingSphere();o.receiveShadow=true;o.castShadow=true;scene.add(o);};
 batch(new THREE.BoxGeometry(1,1,1),stone,caps,'Measured wall stone coping');
 batch(new THREE.IcosahedronGeometry(.5,2),new THREE.MeshStandardMaterial({map:leafCore,color:0x666e46,roughness:.95}),cores,'Observed planted crest cores');
 batch(new THREE.PlaneGeometry(1,1),new THREE.MeshStandardMaterial({map:leafMap,color:0x696a4f,side:THREE.DoubleSide,alphaTest:.4,roughness:.96}),leaves,'Observed crest modeled leaves');
 return {lengthM:maxZ-minZ,triangleCount:ix.length/3,observedAreaFraction:.32,reliefCells:365,estimatedCopingCount:caps.length,estimatedLeafCards:leaves.length};
}
