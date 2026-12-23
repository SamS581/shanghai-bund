import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {promenade,shoreline} from './geography.js';
import wallFit from '../data/reconstruction/kartaview-wall-fit.json' with {type:'json'};
import wallRelief from '../data/reconstruction/kartaview-wall-relief.json' with {type:'json'};
export const flowerBounds=Object.freeze({minZ:135,maxZ:235});
const zMin=wallFit.rectification.zMin,zMax=wallFit.rectification.zMax;
const blend=z=>Math.max(0,Math.min(1,(z-zMin+10)/10,(zMax+10-z)/10));
const wX=(z,measured=true)=>{const old=promenade(z).walkWest-.4,t=measured?blend(z):0;return old*(1-t)+(wallFit.plane.slope*z+wallFit.plane.intercept)*t;};
export function measuredFlowerRelief(z,y,enabled=true){
 if(!enabled||!wallRelief.accepted)return 0;
 const b=wallRelief.bounds;if(z<b.zMin||z>b.zMax||y<b.yMin||y>b.yMax)return 0;
 const W=wallRelief.gridWidth,H=wallRelief.gridHeight,u=(z-b.zMin)/(b.zMax-b.zMin)*(W-1),v=(y-b.yMin)/(b.yMax-b.yMin)*(H-1),x=Math.min(W-2,Math.floor(u)),j=Math.min(H-2,Math.floor(v)),a=u-x,c=v-j,arr=wallRelief.centimetres;
 return .01*((1-c)*((1-a)*arr[j*W+x]+a*arr[j*W+x+1])+c*((1-a)*arr[(j+1)*W+x]+a*arr[(j+1)*W+x+1]));
}
export const flowerDeckHeight=(z,measured=true)=>z<flowerBounds.minZ||z>flowerBounds.maxZ?0:2.94+(measured?blend(z)*(4.1-2.94):0);
export function flowerHeightAt(x,z,measured=true){return x>=wX(z,measured)&&x<=shoreline(z)[0]+.8?flowerDeckHeight(z,measured):0;}
export function flowerLimits(z,measured=true){const p=promenade(z);return {minX:p.roadEast+1.6,maxX:wX(z,measured)-1.25}}
export function walkFlower(pos,yaw,forward,side,dt,running=false,measured=true){
 const speed=(running?5:2.1)*Math.max(0,Math.min(dt,.05))/Math.max(1,Math.hypot(forward,side));
 const z=THREE.MathUtils.clamp(pos.z+(-Math.cos(yaw)*forward-Math.sin(yaw)*side)*speed,flowerBounds.minZ,flowerBounds.maxZ),l=flowerLimits(z,measured);
 return {z,x:THREE.MathUtils.clamp(pos.x+(-Math.sin(yaw)*forward+Math.cos(yaw)*side)*speed,l.minX,l.maxX)};
}
function strip(scene,rows,getLo,getHi,y,material,repeat=1){
 const pos=[],uv=[],index=[];
 for(let i=0;i<rows.length;i++){const z=rows[i],a=getLo(z),b=getHi(z),k=2*i;const h=typeof y==='function'?y(z):y;pos.push(a,h,z,b,h,z);uv.push(a/repeat,z/repeat,b/repeat,z/repeat);if(i)index.push(k-2,k,k-1,k-1,k,k+1);}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(index);g.computeVertexNormals();const mesh=new THREE.Mesh(g,material);mesh.receiveShadow=true;scene.add(mesh);
}
export async function buildFlowerWalk(scene,paving,measured=true,measuredRelief=true){
 const wallX=z=>wX(z,measured),wallHeight=z=>flowerDeckHeight(z,measured);
 const loader=new THREE.TextureLoader();const [flowers,tiles,petals,leaf]=await Promise.all(['bund-flower-wall-2019.webp','bund-lower-paving-2019.webp','bund-flower-petal-card.webp','tree_leaf_card.webp'].map(m=>loader.loadAsync(assetUrl('materials/'+m))));
 for(const t of [flowers,tiles]){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;t.wrapS=THREE.MirroredRepeatWrapping;t.wrapT=THREE.RepeatWrapping;}
 // Keep the full photo height. Its pattern is a rectified 2019 appearance
 // sample, not a claim of today's seasonal planting or exact registration.
 flowers.wrapT=THREE.ClampToEdgeWrapping;
 const fmat=new THREE.MeshStandardMaterial({map:flowers,color:0xffffff,roughness:.87,side:THREE.DoubleSide});
 for(const t of [petals,leaf]){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=4;}
 const stone=new THREE.MeshStandardMaterial({color:0x807e79,roughness:.94});
 const tileMat=new THREE.MeshStandardMaterial({map:tiles,normalMap:paving.normalMap,color:0xffffff,roughness:.9,normalScale:new THREE.Vector2(.24,.24)});
 const dark=new THREE.MeshStandardMaterial({color:0x575756,roughness:.85});
 const cap=new THREE.MeshStandardMaterial({color:0x7b5f48,roughness:.86});
 const rows=Array.from({length:101},(_,i)=>135+i);
 strip(scene,rows,z=>promenade(z).roadEast+.25,wallX,.025,tileMat,4.3);
 strip(scene,rows,wallX,z=>shoreline(z)[0],wallHeight,paving,3);
 // A three-metre retaining wall, estimated from photo scale; give the flower
 // surface small nonplanar relief rather than a perfectly flat image card.
 const pos=[],uv=[],idx=[],NX=580,NY=28;
 for(let i=0;i<=NX;i++){
  const z=135+i/NX*100,x=wallX(z);
  for(let j=0;j<=NY;j++){
   const h=.14+j/NY*(wallHeight(z)-.24),u=(z-135)/6.2,v=j/NY;
   const relief=(.055+.045*Math.sin(i*.77)*Math.cos(j*1.27)+.028*Math.sin(i*1.89+j*2.4))*Math.min(1,Math.min(v,1-v)*10)*(measured?1-.93*blend(z):1);
   pos.push(x-relief+measuredFlowerRelief(z,h,measured&&measuredRelief),h,z);uv.push(u,v);
   if(i&&j){const a=(i-1)*(NY+1)+j-1,b=a+1,c=i*(NY+1)+j-1,d=c+1;idx.push(a,b,c,b,d,c);}
  }
 }
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(idx);g.computeVertexNormals();const wall=new THREE.Mesh(g,fmat);wall.castShadow=true;wall.receiveShadow=true;scene.add(wall);
 // Put the rectified 2017 observed region on the fitted wall itself;
 // uncovered pixels remain the prior attributed 2019 appearance sample.
 // 4.1 m crest is a conservative estimate, not the traced 4.73 m elevation.
 if(measured){
  const q=wallFit.rectification,t=await loader.loadAsync(assetUrl('materials/kartaview-wall-composite.webp'));t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;
  const p=[],uv=[],ix=[],cols=64,rows=28;
  for(let j=0;j<=cols;j++)for(let k=0;k<=rows;k++){
   const z=q.zMin+(q.zMax-q.zMin)*j/cols,y=.14+(4.1-.14)*k/rows,x=wallFit.plane.slope*z+wallFit.plane.intercept-.036+measuredFlowerRelief(z,y,measuredRelief);
   p.push(x,y,z);uv.push(j/cols,k/rows);if(j&&k){const n=j*(rows+1)+k,b=n-1,c=n-(rows+1),d=c-1;ix.push(d,c,b,b,c,n);}
  }
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(p,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ix);geo.computeVertexNormals();
  const m=new THREE.MeshStandardMaterial({map:t,roughness:.94,side:THREE.DoubleSide,transparent:true,depthWrite:false,alphaTest:.03,emissiveMap:t,emissive:0xffffff,emissiveIntensity:.11});const mesh=new THREE.Mesh(geo,m);mesh.name='KartaView 2017 rectified measured wall';mesh.receiveShadow=true;mesh.renderOrder=2;scene.add(mesh);
 }
 // Close the river-side edge down to water level so raising the deck does
 // not leave an unsupported floating slab. Existing railing is raised by
 // the main scene using the same height function.
 const rv=[],ru=[],ri=[];
 for(let i=0;i<rows.length;i++){
  const z=rows[i],x=shoreline(z)[0]+.045,h=wallHeight(z);rv.push(x,-1.25,z,x,h,z);ru.push(z/4,0,z/4,h/4);if(i){const n=i*2;ri.push(n-2,n-1,n,n-1,n+1,n);}
 }
 const rg=new THREE.BufferGeometry();rg.setAttribute('position',new THREE.Float32BufferAttribute(rv,3));rg.setAttribute('uv',new THREE.Float32BufferAttribute(ru,2));rg.setIndex(ri);rg.computeVertexNormals();const rm=stone.clone();rm.side=THREE.DoubleSide;
 const rwall=new THREE.Mesh(rg,rm);rwall.receiveShadow=true;rwall.name='Lower promenade retaining body';scene.add(rwall);

 // A sparse layer of actual petal cutouts and leaf photos adds close-up
 // volume without billboarding the entire flower wall.
 const canvas=document.createElement('canvas');canvas.width=256;canvas.height=128;const cx=canvas.getContext('2d',{willReadFrequently:true});cx.drawImage(flowers.image,0,0,256,128);const pix=cx.getImageData(0,0,256,128).data;
 const redCards=[],greenCards=[];let rng=1949;const rand=()=>((rng=(rng*1664525+1013904223)>>>0)/4294967296);
 for(let k=0;k<2300;k++){
  const z=135+rand()*100,y=.18+rand()*(wallHeight(z)-.34),u=(z-135)/6.2,phase=u%2,texU=phase>1?2-phase:phase,v=(y-.14)/(wallHeight(z)-.24);
  if(measured&&z>=zMin&&z<=zMax)continue;
  const px=Math.min(255,Math.max(0,Math.floor(texU*256))),py=Math.min(127,Math.max(0,Math.floor((1-v)*128))),i=(py*256+px)*4;
  const r=pix[i],g=pix[i+1],b=pix[i+2],size=.075+rand()*.10;
  const item=[wallX(z)-.07-rand()*.065,y,z,size,(rand()-.5)*.7];
  if(r>g*1.3&&r>b*.86&&r>70)redCards.push(item);
  else if(g>r*1.07&&g>b*1.12&&g>35)greenCards.push(item);
 }
 function cards(items,map,color){if(!items.length)return;const mat=new THREE.MeshStandardMaterial({map,color,side:THREE.DoubleSide,alphaTest:.42,roughness:.94});const mesh=new THREE.InstancedMesh(new THREE.PlaneGeometry(1,1),mat,items.length),o=new THREE.Object3D();items.forEach(([x,y,z,size,j],i)=>{o.position.set(x,y,z);o.rotation.set(j,-Math.PI/2+j*.7,rand()*6.28);o.scale.set(size,size,1);o.updateMatrix();mesh.setMatrixAt(i,o.matrix);});mesh.computeBoundingSphere();mesh.castShadow=true;mesh.receiveShadow=true;scene.add(mesh);}
 cards(redCards,petals,0xffffff);cards(greenCards,leaf,0xb1b89b);
 const box=new THREE.BoxGeometry(1,1,1);
 function piece(z1,z2,base,depth,height,material,offset=0){
  const x1=wallX(z1)+offset,x2=wallX(z2)+offset,dx=x2-x1,dz=z2-z1;const o=new THREE.Mesh(box,material);o.position.set((x1+x2)/2,base,(z1+z2)/2);o.scale.set(depth,height,Math.hypot(dx,dz)+.04);o.rotation.y=Math.atan2(dx,dz);o.castShadow=true;o.receiveShadow=true;scene.add(o);
 }
 for(let z=135;z<235;z+=2){piece(z,z+2,.08,.35,.16,stone,-.06);piece(z,z+2,(wallHeight(z)+wallHeight(z+2))/2-.07,.40,.14,cap,-.03);}
 // Dark transverse stone joints visible in the source lower plaza.
 // Exact spacing is estimated and deliberately restricted to this study.
 for(let z=147;z<235;z+=22){const a=promenade(z).roadEast+.3,b=wallX(z);const band=new THREE.Mesh(box,dark);band.position.set((a+b)/2,.034,z);band.scale.set(b-a,.024,.39);scene.add(band);}
 return {triangles:idx.length/3,segmentLength:100,wallHeight:measured?4.1:2.94,measuredMeters:measured?zMax-zMin:0,measuredInliers:measured?wallFit.inliers:0,reliefCells:measured&&measuredRelief&&wallRelief.accepted?wallRelief.measuredCells:0,flowerCards:redCards.length+greenCards.length,source:measured?'© Grab and KartaView Contributors, 2017 · CC BY-SA 4.0; Balon Greyjoy, 2019 · CC0':'Balon Greyjoy, 2019 · CC0',bounds:flowerBounds};
}
