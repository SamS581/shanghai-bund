import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {roadsidePlanterPositions as positions,roadsidePlanterRows,roadsidePlanterLayout as L,roadsidePlanterX} from './roadsidePlanterLayout.js';
// Actual 2017 roadside planter form: four fluted corner piers, open
// curved ribs on each face, planting above, chains between planters.
export async function buildRoadsidePlanters(scene,heightAt,night=false){
 const loader=new THREE.TextureLoader(),[stoneTex,leafTex,flowerTex]=await Promise.all(['roadside-planter-stone-owner2025.webp','tree_leaf_card.webp','bund-flower-petal-card.webp'].map(m=>loader.loadAsync(assetUrl('materials/'+m))));
 for(const t of [stoneTex,leafTex,flowerTex]){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 const stone=new THREE.MeshStandardMaterial({map:stoneTex,color:0xf4efe4,roughness:.88});
 const soil=new THREE.MeshStandardMaterial({color:0x271e17,roughness:1});
 const metal=new THREE.MeshStandardMaterial({color:0x171918,roughness:.68,metalness:.64});
 const leaf=new THREE.MeshStandardMaterial({map:leafTex,color:0x7f9565,alphaTest:.42,side:THREE.DoubleSide,roughness:.92});
 const bloom=new THREE.MeshStandardMaterial({map:flowerTex,color:0xff91d6,alphaTest:.32,side:THREE.DoubleSide,roughness:.9});
 const plinthMat=new THREE.MeshStandardMaterial({color:0x393734,roughness:.79});
 const group=new THREE.Group();group.name='2017 photographed roadside planter row';scene.add(group);
 const w=L.widthM,h=L.heightM,corner=w/2-.12,box=new THREE.BoxGeometry(1,1,1),dummy=new THREE.Object3D();
 const stoneParts=[],plinthParts=[],soilParts=[],leafParts=[],flowerParts=[],chainParts=[],coreParts=[];let pivot=null;const push=(arr,x,y,z,sx,sy,sz,rx=0,ry=0,rz=0)=>{if(pivot){const dx=x-pivot.x,dz=z-pivot.z,c=Math.cos(pivot.yaw),s=Math.sin(pivot.yaw);x=pivot.x+c*dx+s*dz;z=pivot.z-s*dx+c*dz;}dummy.position.set(x,y,z);dummy.rotation.set(rx,ry,rz);if(pivot)dummy.rotateOnWorldAxis(new THREE.Vector3(0,1,0),pivot.yaw);dummy.scale.set(sx,sy,sz);dummy.updateMatrix();arr.push(dummy.matrix.clone());};
 // Each face has arch ribs meeting both corner piers. Build a custom curved
 // solid band: near the corner the ribs descend, at face center they rise.
 const v=[],uv=[],idx=[];const N=24;
 for(let j=0;j<4;j++){
  for(let i=0;i<=N;i++){
   const t=i/N,x=(t-.5)*(2*corner),y=.14+j*.15+.19*Math.sin(Math.PI*t);
   for(const [dy,dz] of [[0,-.055],[.085,-.055],[.085,.055],[0,.055]]){v.push(x,y+dy,dz);uv.push(t,(y+dy)/h);}
   if(i){const a=(j*(N+1)+i-1)*4,b=a+4;for(let c=0;c<4;c++){const d=(c+1)%4;idx.push(a+c,b+c,a+d,a+d,b+c,b+d);}}
  }
 }
 const ribs=new THREE.BufferGeometry();ribs.setAttribute('position',new THREE.Float32BufferAttribute(v,3));ribs.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));ribs.setIndex(idx);ribs.computeVertexNormals();
 const ribParts=[];
 let seed=2634;const rnd=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const world=[];
 for(const {x,z} of positions){
  const ground=heightAt(x,z),base=ground+.19;world.push([x,base,z]);pivot={x,z,yaw:Math.PI/4+Math.atan2(roadsidePlanterX(z+.2)-roadsidePlanterX(z-.2),.4)};
  push(plinthParts,x,ground+.034,z,1.30,.068,1.30);push(plinthParts,x,ground+.12,z,.37,.17,.37);
  for(const sx of [-1,1])for(const sz of [-1,1]){
   const xx=x+sx*corner,zz=z+sz*corner;
   push(stoneParts,xx,base+h*.5,zz,.23,h,.23);
   for(let m=-1;m<=1;m++)for(const face of [0,1]){
    const a=face===0?xx+sx*.125:xx+m*.064,b=face===0?zz+m*.064:zz+sz*.125;
    push(stoneParts,a,base+h*.5,b,.047,h,.047);
   }
  }
  for(let q=0;q<4;q++){
   const yaw=q*Math.PI/2,xx=x+Math.sin(yaw)*corner,zz=z+Math.cos(yaw)*corner;
   push(ribParts,xx,base,zz,1,1,1,0,yaw);
  }
  push(soilParts,x,base+.61,z,1.02,.48,1.02);
  push(coreParts,x,base+.91,z,1.42,.45,1.39);
  for(let i=0;i<260;i++){
   const theta=rnd()*Math.PI*2,r=Math.sqrt(rnd())*.87,xx=x+Math.cos(theta)*r,zz=z+Math.sin(theta)*r,yy=base+.87+(1-r/.95)*.34+(rnd()-.5)*.24;
   push(leafParts,xx,yy,zz,.20+rnd()*.19,.19+rnd()*.18,1,(rnd()-.5)*2,rnd()*6.28,(rnd()-.5)*1.3);
   if(i%8===0)push(flowerParts,xx,yy+.06,zz,.14+rnd()*.09,.14+rnd()*.09,1,rnd(),rnd()*6.28,rnd());
  }
  for(let i=0;i<72;i++){const a=i*Math.PI*2/72,r=.67+.14*rnd();push(leafParts,x+Math.cos(a)*r,base+.62+.23*rnd(),z+Math.sin(a)*r,.21,.26,1,rnd()*.5,a, rnd()*2);}
 }
 pivot=null;
 for(let j=1;j<world.length;j++){
  if(world[j][2]-world[j-1][2]>5)continue;
  const [xa,ya,za]=world[j-1],[xb,yb,zb]=world[j],dz=zb-za,dx=xb-xa,len=Math.hypot(dx,dz),u=L.widthM*.63/len;
  for(let i=0;i<=26;i++){
   const t=u+(1-2*u)*i/26,yy=ya*(1-t)+yb*t+.57-.30*Math.sin(Math.PI*i/26);
   push(chainParts,xa+dx*t,yy,za+dz*t,1,1,1,Math.PI/2+(i%2)*Math.PI/2,Math.atan2(dx,dz),0);
  }
 }
 function batch(geo,mat,arr,name){const o=new THREE.InstancedMesh(geo,mat,arr.length);o.name=name;arr.forEach((m,i)=>o.setMatrixAt(i,m));o.computeBoundingSphere();o.castShadow=true;o.receiveShadow=true;group.add(o);}
 batch(box,plinthMat,plinthParts,'Dark square plinth and central foot');batch(box,stone,stoneParts,'Fluted limestone corner piers');batch(ribs,stone,ribParts,'Curved planter ribs');batch(box,soil,soilParts,'Dark inset behind stone ribs');batch(new THREE.IcosahedronGeometry(.5,2),new THREE.MeshStandardMaterial({color:0x35412a,roughness:1}),coreParts,'Dense foliage core');batch(new THREE.PlaneGeometry(1,1),leaf,leafParts,'Individual plant leaf cards');batch(new THREE.PlaneGeometry(1,1),bloom,flowerParts,'Individual flowering cards');batch(new THREE.TorusGeometry(.046,.014,6,10),metal,chainParts,'Interlinked dark metal chains');
 return {planters:positions.length,chainLinks:chainParts.length,leafCards:leafParts.length,flowerCards:flowerParts.length,span:roadsidePlanterRows.reduce((sum,row)=>sum+row.at(-1).z-row[0].z,0),rows:roadsidePlanterRows.length,source:'Owner-authorized 2025 planter material; 2017 KartaView shape/spacing evidence, CC BY-SA 4.0',estimate:true};
}
