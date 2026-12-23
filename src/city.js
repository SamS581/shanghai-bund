import {signalTowerId,makeSignalTower} from './gutzlaffTower.js';
import * as THREE from 'three';
import {bundCenterId,makeBundCenter} from './bundCenter.js';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import {map,center,towerCenter} from './geography.js';
import {addLandmark,landmarkBodyHeights,isDetailedLandmark} from './landmarks.js';
import {resolvedHeight} from './heights.js';
import {capturedSector} from './skylineProxy.js';
import overture from '../data/overture-context.json' with {type:'json'};

const cube=new THREE.BoxGeometry(1,1,1);
const material=(color,roughness=.83,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
let randomState=829;
function rand(){randomState=(1664525*randomState+1013904223)>>>0;return randomState/4294967296;}
function facadeTexture(modern=false){
  const c=document.createElement('canvas');c.width=256;c.height=256;const g=c.getContext('2d');
  g.fillStyle=modern?'#6a8492':'#b9ab94';g.fillRect(0,0,256,256);
  for(let i=0;i<8000;i++){g.fillStyle=rand()>.5?'#ffffff10':'#2d251e0c';g.fillRect(rand()*256,rand()*256,2,2)}
  if(modern){for(let i=0;i<4;i++){g.fillStyle=i%2?'#859eac':'#71909e';g.fillRect(i*64+3,5,58,233);g.fillStyle='#bbc6c9';g.fillRect(i*64,0,3,256)}g.fillStyle='#edf3f2';g.fillRect(0,241,256,4)}
  else{
    g.fillStyle='#7d7365';g.fillRect(0,0,256,4);g.fillRect(0,235,256,6);
    g.fillStyle='#cabca6';g.fillRect(59,22,138,204);g.fillStyle='#827864';g.fillRect(68,25,120,193);
    g.fillStyle='#36454b';g.fillRect(76,34,104,177);
    g.fillStyle='#53646a';g.fillRect(80,38,45,80);g.fillRect(132,38,44,80);
    g.fillStyle='#ac9b82';g.fillRect(126,34,6,177);g.fillRect(76,120,104,6);
    g.fillStyle='#ded0b8';g.fillRect(53,220,150,10);g.fillRect(60,18,136,8);
  }
  const t=new THREE.CanvasTexture(c);t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;return t;
}
function nightWindows(modern=false){
 const c=document.createElement('canvas');c.width=c.height=256;const g=c.getContext('2d');
 g.fillStyle=modern?'#19212b':'#493c27';g.fillRect(0,0,256,256);
 if(modern){
  for(let i=0;i<4;i++)for(let j=0;j<3;j++){
   const v=rand()>.27;g.fillStyle=v?['#e4c995','#a2b6d0','#589dc7'][Math.floor(rand()*3)]:'#171d27';
   g.fillRect(i*64+8,j*84+10,43,52);
  }
 }else{
  g.fillStyle='#af9762';g.fillRect(76,34,104,177);
  g.fillStyle='#20170b';g.fillRect(126,34,6,177);g.fillRect(76,120,104,6);
 }
 const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.colorSpace=THREE.SRGBColorSpace;return t;
}
function applyNightWindows(m,modern){
 m.emissive.setHex(0xffffff);m.emissiveMap=nightWindows(modern);m.emissiveIntensity=modern?.62:.65;
 m.onBeforeCompile=shader=>{
  // Repeat window geometry, not occupancy: vary individual floor/bay illumination.
  shader.fragmentShader=shader.fragmentShader.replace('#include <emissivemap_fragment>',`#include <emissivemap_fragment>
   #ifdef USE_EMISSIVEMAP
   vec2 cell=floor(vEmissiveMapUv);float occupancy=fract(sin(dot(cell,vec2(12.9898,78.233)))*43758.5453);
   totalEmissiveRadiance*=mix(0.28,0.88,smoothstep(0.2,0.55,occupancy));
   #endif`);
 };
 m.customProgramCacheKey=()=>modern?'night-modern-v1':'night-historic-v1';
}
function polygonMesh(ring,h,wall,roof){
  const positions=[],uv=[],indices=[];
  for(let i=0;i<ring.length;i++){
    const [x,z]=ring[i],[nx,nz]=ring[(i+1)%ring.length];
    const len=Math.hypot(nx-x,nz-z);if(len<.01)continue;
    const k=positions.length/3,n=Math.max(1,Math.round(len/(wall.map===null?4:4.1))),v=Math.max(1,Math.round(h/3.7));
    positions.push(x,0,z,nx,0,nz,nx,h,nz,x,h,z);uv.push(0,0,n,0,n,v,0,v);
    indices.push(k,k+1,k+2,k,k+2,k+3);
  }
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(indices);geo.computeVertexNormals();
  const o=new THREE.Mesh(geo,wall);
  const shape=new THREE.Shape(ring.map(([x,z])=>new THREE.Vector2(x,-z)));
  const top=new THREE.Mesh(new THREE.ShapeGeometry(shape),roof);top.rotation.x=-Math.PI/2;top.position.y=h;
  const g=new THREE.Group();g.add(o,top);return g;
}
function box(scene,x,y,z,w,h,d,m,rot=0){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.y=rot;o.receiveShadow=true;scene.add(o);return o}
function cyl(scene,x,y,z,r1,r2,h,m,sides=32){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,sides),m);o.position.set(x,y,z);scene.add(o);return o}
function sphere(scene,x,y,z,r,m,ys=1){const o=new THREE.Mesh(new THREE.SphereGeometry(r,48,24),m);o.position.set(x,y,z);o.scale.y=ys;scene.add(o);return o}
function loft(scene,x,z,sections,mat,sides=48,triangular=false){
  const pts=[],uv=[],ind=[];
  sections.forEach(([y,r,rotation],j)=>{for(let i=0;i<=sides;i++){let local=i/sides*Math.PI*2,a=local+rotation;const radius=r*(triangular?.85+.15*Math.cos(3*local):1);pts.push(x+Math.cos(a)*radius,y,z+Math.sin(a)*radius);uv.push(i/sides*24,y/4)}if(j)for(let i=0;i<sides;i++){let k=(j-1)*(sides+1)+i;ind.push(k,k+1,k+sides+2,k,k+sides+2,k+sides+1)}});
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(pts,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ind);geo.computeVertexNormals();const o=new THREE.Mesh(geo,mat);scene.add(o);
}
export function buildCity(scene,landmarkStone,night=false,facadeMaps=null,tileContext=false,capturedFacade=false,photoSkyline=false,julySkyline=false){
  const historic=material(0xffffff),modern=material(0xc4d2dc,.48,.12),roof=material(0x8a8c82),bronze=material(0x91a59d,.5,.2),stone=material(0xbbad98),dark=material(0x4e666f,.45,.38);
  historic.map=facadeTexture();modern.map=facadeTexture(true);historic.side=modern.side=THREE.DoubleSide;
  const neonBlue=new THREE.MeshStandardMaterial({color:0x157ccb,emissive:0x37acff,emissiveIntensity:3.4,roughness:.35});
  const neonWarm=new THREE.MeshStandardMaterial({color:0xd1a766,emissive:0xffbc63,emissiveIntensity:2.8,roughness:.55});
  if(night){applyNightWindows(historic,false);applyNightWindows(modern,true);historic.color.setHex(0x9c8a74);modern.color.setHex(0x7e92ab);landmarkStone.emissive.setHex(0x9b7041);landmarkStone.emissiveIntensity=.22;stone.emissive.setHex(0xa87d4c);stone.emissiveIntensity=.23;}
  const batches=new Map();
  function queue(g,target=batches){g.updateMatrixWorld(true);g.traverse(o=>{if(!o.isMesh)return;const geom=o.geometry.clone().applyMatrix4(o.matrixWorld);const non=geom.index?geom.toNonIndexed():geom;const list=target.get(o.material)||[];list.push(non);target.set(o.material,list);});}
  const eastLow=historic.clone(),eastRoof=roof.clone();if(night)applyNightWindows(eastLow,false);
  const glassVariants=[0xa8bcca,0xc0c7cc,0x89a6b1,0x9eb9cb,0xb1b2af].map(c=>{const m=modern.clone();if(!night)m.color.setHex(c);else applyNightWindows(m,true);return m;});
  const curtainWall=b=>glassVariants[Number(b.id)%glassVariants.length];
  const special=new Set(['10691100','165792123','376075961','40778038']);
  for(const b of map.west){
    // Untagged structure crosses the promenade and obscures the verified camera photograph.
    // Retain its source footprint in the database; omit above-grade mass until its elevation is resolved.
    if(b.id==='160033736'||b.id==='178407326')continue;
    if(b.id===signalTowerId&&facadeMaps?.signalTower){queue(makeSignalTower(b,facadeMaps.signalTower,night));continue;}
    if(['178407323','178407328','178407330','178407333'].includes(b.id)){if(facadeMaps?.dayLandmark2022||facadeMaps?.iconicNight?.['customs-night-body'])continue;const roofPart=polygonMesh(b.ring,5.5,historic,roof);roofPart.position.y=40;queue(roofPart);continue;}
    const h=landmarkBodyHeights[b.id]??resolvedHeight(b).height;
    const captured=capturedFacade&&b.id==='178408810';
    // Recess the authored front proxy only in experimental capture mode so the
    // sparse, incompletely sampled measured patch does not vanish inside it.
    const ring=captured?b.ring.map(([x,z])=>x>-13?[x-2.25*.91,z+2.25*.414]:[x,z]):b.ring;
    const m=polygonMesh(ring,h,historic,roof);queue(m);
    if(isDetailedLandmark(b.id)){const landmark=addLandmark(scene,b,landmarkStone,night,facadeMaps);if(landmark){
      if(captured){landmark.position.x-=2.25*.91;landmark.position.z+=2.25*.414;}
      queue(landmark);landmark.removeFromParent()
    }}
  }
  // Dedicated waterfront structures derived from their mapped footprints.
  // The museum's two river-facing halls use published dimensions; other
  // ornament and surface appearance are approximate, not captured geometry.
  const museumGranite=material(0xdbdcd7,.7),museumGlass=material(0x425b66,.24,.25);
  if(night){museumGlass.emissive.setHex(0x446f8b);museumGlass.emissiveIntensity=.8;}
  const conventionStone=material(0xd5c6aa,.78);conventionStone.map=historic.map;
  const globeMat=material(0x7bb8bd,.32,.28);
  const globeCanvas=document.createElement('canvas');globeCanvas.width=512;globeCanvas.height=256;const gg=globeCanvas.getContext('2d');
  gg.fillStyle='#78afb4';gg.fillRect(0,0,512,256);
  for(let i=0;i<16;i++)for(let j=0;j<8;j++){gg.fillStyle=['#7eb5b9','#87b6b6','#92bdbe','#69a1ad'][(i*7+j*3)%4];gg.fillRect(i*32+1,j*32+1,30,30)}
  gg.strokeStyle='#c2d4c8';gg.lineWidth=1;
  for(let i=0;i<=16;i++){gg.beginPath();gg.moveTo(i*32,0);gg.lineTo(i*32,256);gg.stroke();}
  for(let i=0;i<=8;i++){gg.beginPath();gg.moveTo(0,i*32);gg.lineTo(512,i*32);gg.stroke();}
  globeMat.map=new THREE.CanvasTexture(globeCanvas);globeMat.map.colorSpace=THREE.SRGBColorSpace;
  if(night){globeMat.emissive.setHex(0x478a92);globeMat.emissiveIntensity=.75;}
  for(const b of map.east){
    if(photoSkyline&&capturedSector(...towerCenter(b),night,julySkyline))continue;
    if(b.id==='803292747'){
      queue(polygonMesh(b.ring,30,museumGranite,museumGranite));
      const z=(-87.79-33.26)/2;
      for(const [y,h] of [[10,6],[20.5,11]]){
        box(scene,513.1,y,z,.65,h,53,museumGlass);
        for(let i=-8;i<=8;i++)box(scene,512.72,y,z+i*3,.12,h,.09,museumGranite);
      }
      box(scene,513.0,6,z,.9,.6,54,museumGranite);box(scene,513.0,14,z,.9,.7,54,museumGranite);box(scene,513.0,27,z,.9,.75,54,museumGranite);
      continue;
    }
    if(b.id==='40778072'){
      queue(polygonMesh(b.ring,22.2,conventionStone,roof));
      // Curved portions of the OSM outline indicate the two globe bases.
      sphere(scene,613,27,-248,25,globeMat,.97);
      sphere(scene,539,22,-145,19,globeMat,.95);
      continue;
    }
    if(b.id==='40779113'){
      const {height:h}=resolvedHeight(b);
      queue(polygonMesh(b.ring,h,curtainWall(b),museumGranite));
      continue;
    }
    if(!special.has(b.id)){
      const {height:h,source}=resolvedHeight(b);
      if(source.startsWith('CVU')){
        const [x,z]=center(b),base=Math.min(24,h*.12);
        queue(polygonMesh(b.ring,base,eastLow,eastRoof));
        if(b.id==='164971470'){
          // The OSM polygon is the shared complex; model two approximate shafts.
          for(const [ox,oz] of [[-17,-20],[18,18]]){
            const ring=[[-17,-21],[17,-21],[17,21],[-17,21]].map(([dx,dz])=>[x+ox+dx,z+oz+dz]);
            const g=polygonMesh(ring,h-base,curtainWall(b),eastRoof);g.position.y=base;queue(g);
          }
        }else{
          const ring=b.ring.map(([a,c])=>[x+(a-x)*.68,z+(c-z)*.68]);
          const g=polygonMesh(ring,h-base,curtainWall(b),eastRoof);g.position.y=base;queue(g);
        }
      }else queue(polygonMesh(b.ring,h,h<35?eastLow:curtainWall(b),eastRoof));
      continue
    }
    const [x,z]=towerCenter(b);
    if(b.id==='165792123'){
      const sections=Array.from({length:100},(_,i)=>{const t=i/99;return [632*t,54*(1-.43*t),t*2.1]});
      // Rounded triangular envelope, sampled into a smooth continuously twisting shell.
      const shanghaiMaterial=modern.clone();
      if(night){shanghaiMaterial.color.setHex(0x506c91);shanghaiMaterial.emissive.setHex(0x4f8fca);shanghaiMaterial.emissiveIntensity=.6;applyNightWindows(shanghaiMaterial,true);shanghaiMaterial.emissive.setHex(0x8acbff);shanghaiMaterial.emissiveIntensity=.48;}
      loft(scene,x,z,sections,shanghaiMaterial,48,true);loft(scene,x,z,[[630,30.7,2.1],[632,.1,2.1]],dark,48,true);
      if(night){const ps=sections.map(([y,r,rot])=>new THREE.Vector3(x+Math.cos(rot+Math.PI*2/3)*r*1.025,y,z+Math.sin(rot+Math.PI*2/3)*r*1.025));const curve=new THREE.CatmullRomCurve3(ps);scene.add(new THREE.Mesh(new THREE.TubeGeometry(curve,100,1.6,6,false),neonBlue));const ring=new THREE.Mesh(new THREE.TorusGeometry(27,1.25,8,48),neonBlue);ring.rotation.x=Math.PI/2;ring.position.set(x,628,z);scene.add(ring);}

    }else if(b.id==='10691100'){
      // Two tapered piers and a bridge leave the distinctive trapezoidal aperture open.
      const shape=new THREE.Shape();shape.moveTo(-32,0);shape.lineTo(32,0);shape.lineTo(29,380);shape.lineTo(21,492);shape.lineTo(-21,492);shape.lineTo(-29,380);shape.closePath();
      const hole=new THREE.Path();hole.moveTo(-19,438);hole.lineTo(19,438);hole.lineTo(17,480);hole.lineTo(-17,480);hole.closePath();shape.holes.push(hole);
      const geo=new THREE.ExtrudeGeometry(shape,{depth:44,bevelEnabled:false});
      // Face the waterfront, with the aperture visible from a west/northwest viewpoint.
      const swfcMaterial=modern.clone();swfcMaterial.color.setHex(0x98b4c1);if(night){swfcMaterial.emissive.setHex(0x205280);swfcMaterial.emissiveIntensity=.37;}const pos=geo.attributes.position,uv=geo.attributes.uv;
      for(let i=0;i<pos.count;i++)uv.setXY(i,(pos.getX(i)+pos.getZ(i)*.9)/4.1,pos.getY(i)/3.7);
      const o=new THREE.Mesh(geo,swfcMaterial);o.rotation.y=-Math.PI/2-.25;const normal=new THREE.Vector3(0,0,1).applyAxisAngle(new THREE.Vector3(0,1,0),o.rotation.y);o.position.set(x-normal.x*22,0,z-normal.z*22);scene.add(o);
      if(night){const outline=new THREE.Group();outline.rotation.y=o.rotation.y;outline.position.copy(o.position);scene.add(outline);const corners=[[-19,438],[19,438],[17,480],[-17,480],[-19,438]];for(let i=1;i<corners.length;i++){const a=corners[i-1],b=corners[i],mid=[(a[0]+b[0])/2,(a[1]+b[1])/2],len=Math.hypot(b[0]-a[0],b[1]-a[1]),edge=new THREE.Mesh(new THREE.BoxGeometry(len,1.15,1.15),neonBlue);edge.position.set(mid[0],mid[1],44.4);edge.rotation.z=Math.atan2(b[1]-a[1],b[0]-a[0]);outline.add(edge);const opposite=edge.clone();opposite.position.z=-.4;outline.add(opposite);}}

    }else if(b.id==='376075961'){
      for(let i=0;i<12;i++){const y=i*29,r=36*(1-i*.057);cyl(scene,x,y+14.5,z,r*.89,r,29,modern,8);cyl(scene,x,y+27,z,r*.98,r*.98,2,night?neonWarm:stone,8)}
      for(let i=0;i<5;i++)cyl(scene,x,348+i*11,z,15-i*2.6,17-i*2.6,11,dark,8);
      cyl(scene,x,411.5,z,.6,2,18,dark,16);
    }else{
      const pink=material(0x984f65,.32,.16);if(night){pink.color.setHex(0xbd163e);pink.emissive.setHex(0xff183e);pink.emissiveIntensity=1.2;}const core=stone.clone();if(night){core.emissive.setHex(0xe02037);core.emissiveIntensity=.48;}cyl(scene,x,190,z,5,9,380,core);
      for(let i=0;i<3;i++){const a=i*Math.PI*2/3;cyl(scene,x+Math.cos(a)*7,185,z+Math.sin(a)*7,3,3.4,370,core);}
      for(let y=125;y<242;y+=15){const o=new THREE.Mesh(new THREE.TorusGeometry(9,.6,5,24),dark);o.rotation.x=Math.PI/2;o.position.set(x,y,z);scene.add(o);}
      for(let y of [83,95,107,251,263,275]){const rad=y>200?22:23;const o=new THREE.Mesh(new THREE.TorusGeometry(rad,.45,6,40),dark);o.rotation.x=Math.PI/2;o.position.set(x,y,z);scene.add(o);}for(const [y,r] of [[95,25],[263,23],[350,7]])sphere(scene,x,y,z,r,pink);
      cyl(scene,x,424,z,.7,2,88,night?pink:dark);for(let i=0;i<3;i++){const a=i*2*Math.PI/3;const beam=new THREE.Mesh(new THREE.CylinderGeometry(5,5,110,12),stone);const p1=new THREE.Vector3(x+Math.cos(a)*37,0,z+Math.sin(a)*37),p2=new THREE.Vector3(x+Math.cos(a)*7,105,z+Math.sin(a)*7);beam.position.copy(p1).add(p2).multiplyScalar(.5);beam.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),p2.sub(p1).normalize());scene.add(beam)}
    }
  }
  // Separate contextual material batches by bank so photography projection
  // cannot select a bank using a cross-river aggregate bounding box.
  const contextMats={west:[historic.clone(),modern.clone(),roof.clone()],east:[eastLow.clone(),modern.clone(),eastRoof.clone()]};
  if(night)for(const bank of Object.values(contextMats)){applyNightWindows(bank[0],false);applyNightWindows(bank[1],true);}
  const tiles=new Map();
  // The two satellite footprints immediately in front of the museum's
  // glass facade are not confirmed above-grade buildings. A current reference
  // photograph shows unobstructed glass; retain source records but omit masses.
  const unresolvedMuseum=new Set(['ovt-54b82ebf-9fac-4284-99ae-c799941e92a2','ovt-6013eccb-2bc0-4b34-8db3-d6858f5c0923']);
  for(const b of overture.context){
    if(unresolvedMuseum.has(b.id)||(photoSkyline&&b.bank==='east'&&capturedSector(...center(b),night,julySkyline)))continue;
    if(b.id===bundCenterId&&facadeMaps?.bundCenter){queue(makeBundCenter(b,facadeMaps.bundCenter,night));continue;}
    const {height:h}=resolvedHeight(b),[low,high,top]=contextMats[b.bank];
    const [x,z]=center(b),key=tileContext?b.bank+':'+Math.floor(x/240)+':'+Math.floor(z/240):b.bank;
    if(!tiles.has(key))tiles.set(key,new Map());
    queue(polygonMesh(b.ring,h,h<35?low:high,top),tiles.get(key));
  }
  // Batch within spatial tiles, not one huge bank-wide buffer. A tile outside
  // the camera frustum can be skipped independently by the renderer.
  for(const group of [batches,...tiles.values()])for(const [mat,geometries] of group){
    const merged=mergeGeometries(geometries,false);if(!merged)throw new Error('City geometry batch failed');
    merged.computeBoundingSphere();scene.add(new THREE.Mesh(merged,mat));for(const g of geometries)g.dispose();
  }
}
