import * as THREE from 'three';
import {addMeasuredBankUpper,addPeaceNorth} from './promenadeArchitecture.js';
import {centralRowHeights,addCentralRow} from './centralRow.js';
import {southernHeights,addSouthernLandmark} from './southernLandmarks.js';
import {northernHeights,addNorthernLandmark} from './northernLandmarks.js';
const cube=new THREE.BoxGeometry(1,1,1);
const mat=(c,r=.7,m=0)=>new THREE.MeshStandardMaterial({color:c,roughness:r,metalness:m});
const trim=mat(0xbeb9ab), recess=mat(0x303a3d,.52,.09), frame=mat(0x555c57,.7,.1), copper=mat(0x436660,.46,.25), roof=mat(0x9a9c93), cream=mat(0xe8e0c6), hand=mat(0x303638), darkStone=mat(0x96978d);
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);g.add(o);return o}
function cylinder(g,x,y,z,r1,r2,h,m,s=16){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,s),m);o.position.set(x,y,z);g.add(o);return o}
export function frontEdge(ring){
 let best;
 for(let i=0;i<ring.length;i++){
  let a=ring[i],b=ring[(i+1)%ring.length];if(a[1]>b[1])[a,b]=[b,a];
  const x=(a[0]+b[0])/2,z=(a[1]+b[1])/2,dx=b[0]-a[0],dz=b[1]-a[1],len=Math.hypot(dx,dz);
  if(len<8||dz/len<.8)continue;
  // Strongly prefer the east-facing, longest frontage rather than the rear.
  const score=x+Math.min(30,len)*.25;
  if(!best||score>best.score)best={x,z,len,angle:Math.atan2(dx,dz),score};
 }
 if(best){
  const dx=Math.sin(best.angle),dz=Math.cos(best.angle),projections=[];
  // OSM sometimes splits a single straight street-facing wall into several edges.
  for(const [x,z] of ring){const vx=x-best.x,vz=z-best.z;if(Math.abs(vx*dz-vz*dx)<.85)projections.push(vx*dx+vz*dz)}
  if(projections.length>=2){const lo=Math.min(...projections),hi=Math.max(...projections),mid=(lo+hi)/2;best.x+=mid*dx;best.z+=mid*dz;best.len=hi-lo;}
 }
 return best;
}
function plane(g,width,height,stone){
 const geo=new THREE.PlaneGeometry(width,height);const uv=geo.attributes.uv;
 for(let i=0;i<uv.count;i++)uv.setXY(i,uv.getX(i)*width/3.5,uv.getY(i)*height/3.5);
 const o=new THREE.Mesh(geo,stone);o.rotation.y=Math.PI/2;o.position.set(.12,height/2,0);g.add(o);
}
function window(g,z,y,w,h,arch=false){
 box(g,.19,y,z,.23,h+.36,w+.38,trim);
 box(g,.33,y,z,.10,h,w,recess);
 box(g,.4,y,z,.09,h,.055,frame);
 box(g,.4,y,z,.09,.055,w,frame);
 box(g,.41,y-h/2-.16,z,.48,.22,w+.5,trim);
 if(arch){const o=new THREE.Mesh(new THREE.CircleGeometry(w/2,20,0,Math.PI),recess);o.rotation.y=Math.PI/2;o.position.set(.42,y+h/2,z);g.add(o)}
}
function column(g,z,base,h,r,x=1.3){
 box(g,x,base+.18,z,r*2.6,.36,r*2.6,trim);
 cylinder(g,x,base+h/2,z,r*.82,r,h,trim,20);
 // Ringed capital and plinth catch highlights in oblique views.
 cylinder(g,x,base+.37,z,r*1.17,r*1.17,.26,trim);
 cylinder(g,x,base+h-.2,z,r*1.18,r*.82,.38,trim);
 box(g,x,base+h+.18,z,r*2.35,.36,r*2.35,trim);
}
function cornice(g,y,w,depth=.9){box(g,.2,y,0,depth,.36,w,trim);box(g,.3,y+.33,0,depth+.25,.28,w+.25,trim);}
function pediment(g,x,z,base,w,h){
 const shape=new THREE.Shape();shape.moveTo(-w/2,0);shape.lineTo(w/2,0);shape.lineTo(0,h);shape.closePath();
 const o=new THREE.Mesh(new THREE.ExtrudeGeometry(shape,{depth:.5,bevelEnabled:true,bevelThickness:.12,bevelSize:.12,bevelSegments:1}),trim);o.rotation.y=Math.PI/2;o.position.set(x,base,z);g.add(o);
 box(g,x+.22,base, z,.9,.4,w+.6,trim);
}
function photoDome(g,x,z,maps){
 const stone=mat(0xcfc7b7,.88);stone.map=maps['hsbc-dome-stone-2022'].clone();stone.map.wrapS=stone.map.wrapT=THREE.RepeatWrapping;stone.map.repeat.set(5,2);stone.map.needsUpdate=true;
 const drumMat=new THREE.MeshStandardMaterial({map:maps['hsbc-drum-2022'],roughness:.88});
 const r=10.1,apothem=r*Math.cos(Math.PI/8);
 cylinder(g,x,34.0,z,r,r+.7,1.2,trim,8);
 const core=cylinder(g,x,38.4,z,r,r,8.4,trim,8);core.rotation.y=Math.PI/8;
 for(let i=0;i<8;i++){
  const a=i*Math.PI/4,px=Math.sin(a),pz=Math.cos(a);
  const panel=new THREE.Mesh(new THREE.PlaneGeometry(2*r*Math.sin(Math.PI/8),8.05),drumMat);panel.rotation.y=a;panel.position.set(x+px*(apothem+.05),38.4,z+pz*(apothem+.05));g.add(panel);
  for(const d of [-.33,.33]){const t=2*r*Math.sin(Math.PI/8)*d;const pilaster=box(g,x+px*(apothem+.24)+pz*t,38.4,z+pz*(apothem+.24)-px*t,.44,8.2,.66,trim);pilaster.rotation.y=a;}
  for(let j=0;j<8;j++){const t=(j-3.5)*.64;const baluster=box(g,x+px*(apothem+.52)+pz*t,41.25,z+pz*(apothem+.52)-px*t,.19,.80,.24,trim);baluster.rotation.y=a;}
 }
 cylinder(g,x,42.6,z,r+.27,r+.27,.62,trim,8);cylinder(g,x,43.1,z,r-.65,r+.13,.55,stone,48);
 const dm=new THREE.Mesh(new THREE.SphereGeometry(r-.7,64,28,0,Math.PI*2,0,Math.PI/2),stone);dm.position.set(x,43.25,z);dm.scale.y=.72;g.add(dm);
 for(let i=0;i<12;i++){
  const a=i*Math.PI/6,pts=[];for(let j=0;j<=18;j++){const t=.16+j*(Math.PI/2-.16)/18;pts.push(new THREE.Vector3(x+(r-.66)*Math.sin(t)*Math.cos(a),43.25+(r-.66)*.72*Math.cos(t),z+(r-.66)*Math.sin(t)*Math.sin(a)));}
  g.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts),18,.035,5,false),stone));
 }
 cylinder(g,x,50.1,z,1.75,2.25,.5,trim,32);cylinder(g,x,51.0,z,.85,1.45,1.35,trim,24);cylinder(g,x,53.0,z,.06,.07,2.8,hand,8);
 // 1925 contemporary architectural journal gives 180 ft to finial.
 const star=new THREE.Shape();for(let j=0;j<10;j++){const t=Math.PI/2+j*Math.PI/5,rr=j%2?.15:.36;const xx=Math.cos(t)*rr,yy=Math.sin(t)*rr;j?star.lineTo(xx,yy):star.moveTo(xx,yy);}star.closePath();
 const sm=new THREE.Mesh(new THREE.ExtrudeGeometry(star,{depth:.08,bevelEnabled:false}),mat(0x883b32,.75));sm.position.set(x,54.5,z);g.add(sm);
}
function dome(g,x,y,z,r,night=false){
 cylinder(g,x,y+2,z,r*.9,r,4,trim,48);
 for(let i=0;i<16;i++){const a=i*Math.PI/8;cylinder(g,x+Math.cos(a)*r*.91,y+2,z+Math.sin(a)*r*.91,.22,.27,3.8,trim,8);}
 const domeMat=night?roof.clone():roof;if(night){domeMat.color.setHex(0x7e765f);domeMat.emissive.setHex(0xeac88b);domeMat.emissiveIntensity=.66;}
 const o=new THREE.Mesh(new THREE.SphereGeometry(r,48,24,0,Math.PI*2,0,Math.PI/2),domeMat);o.scale.y=.78;o.position.set(x,y+4,z);g.add(o);
 cylinder(g,x,y+4+r*.78+1,z,1.1,1.4,2,trim);cylinder(g,x,y+4+r*.78+2.8,z,.07,.08,3.4,hand,8);
}
function clockTower(g,x,y,z,maps=null,dayMaps=null){
 box(g,x,y+7,z,12,14,12,darkStone);
 for(let i=0;i<4;i++){const a=i*Math.PI/2,side=new THREE.Group();side.position.set(x+Math.cos(a)*6.05,y,z-Math.sin(a)*6.05);side.rotation.y=a;g.add(side);if(dayMaps){const tex=dayMaps[i%2?'customs-shaft-south-2022':'customs-shaft-east-2022'];const mat=new THREE.MeshStandardMaterial({map:tex,roughness:.92});mat.userData.fixedPhoto=true;const face=new THREE.Mesh(new THREE.PlaneGeometry(12,14),mat);face.rotation.y=Math.PI/2;face.position.set(.30,7,0);side.add(face);}else if(maps?.['customs-clock-shaft-night']){const mat=new THREE.MeshBasicMaterial({map:maps['customs-clock-shaft-night'],toneMapped:false});mat.userData.fixedPhoto=true;const face=new THREE.Mesh(new THREE.PlaneGeometry(12,14),mat);face.rotation.y=Math.PI/2;face.position.set(.30,7,0);side.add(face);}else{for(let n=-2;n<=2;n++){box(side,.12,7,n*2.0,.25,11,.32,trim);if(n<2)box(side,.14,7,n*2+1,.15,7.5,1.05,recess);}box(side,.17,1.5,0,.5,.5,12.2,trim);box(side,.17,12.8,0,.5,.6,12.2,trim);}}
 corniceTower(g,x,y+14,z,12.8);
 box(g,x,y+19,z,10.4,10,10.4,trim);
 for(let i=0;i<4;i++){
  const angle=i*Math.PI/2,local=new THREE.Group();local.position.set(x+Math.cos(angle)*5.25,y+19.7,z-Math.sin(angle)*5.25);local.rotation.y=angle;g.add(local);
  if(dayMaps){const tex=dayMaps[i%2?'customs-clock-south-2022':'customs-clock-east-2022'];const mat=new THREE.MeshStandardMaterial({map:tex,roughness:.92});mat.userData.fixedPhoto=true;const face=new THREE.Mesh(new THREE.CircleGeometry(2.7,64),mat);face.rotation.y=Math.PI/2;face.position.set(.18,0,0);local.add(face);const ring=new THREE.Mesh(new THREE.TorusGeometry(2.74,.12,8,64),hand);ring.rotation.y=Math.PI/2;ring.position.x=.22;local.add(ring);box(local,.09,4,0,.35,.35,7.6,trim);continue;}if(maps?.['customs-clock-night']){const mat=new THREE.MeshBasicMaterial({map:maps['customs-clock-night'],toneMapped:false});mat.userData.fixedPhoto=true;const face=new THREE.Mesh(new THREE.PlaneGeometry(10.4,10),mat);face.rotation.y=Math.PI/2;face.position.set(.18,-.7,0);local.add(face);continue;}
  const dial=new THREE.Mesh(new THREE.CircleGeometry(2.7,64),cream);dial.rotation.y=Math.PI/2;local.add(dial);dial.position.x=.03;
  const ring=new THREE.Mesh(new THREE.TorusGeometry(2.74,.12,8,64),hand);ring.rotation.y=Math.PI/2;ring.position.x=.08;local.add(ring);
  for(let n=0;n<12;n++){let theta=n*Math.PI/6;let tick=box(local,.12,Math.cos(theta)*2.25,Math.sin(theta)*2.25,.15,.28,.08,hand);tick.rotation.x=theta;}
  let a=box(local,.16,.6,-.2,.1,1.6,.11,hand);a.rotation.x=-.32;let b=box(local,.18,.13,.78,.1,.12,1.7,hand);b.rotation.x=-.16;
  box(local,.09,4.0,0,.35,.35,7.6,trim);
 }
 corniceTower(g,x,y+24.5,z,11.2);
 if(dayMaps){
  cylinder(g,x,y+26.7,z,3.65,4.4,4.2,trim,8);
  for(let i=0;i<8;i++){
   const a=i*Math.PI/4+Math.PI/8,px=Math.cos(a),pz=Math.sin(a);
   const q=box(g,x+px*3.66,y+27,z+pz*3.66,.12,1.67,1.55,recess);q.rotation.y=-a;
   const arch=new THREE.Mesh(new THREE.CircleGeometry(.78,16,0,Math.PI),recess);arch.position.set(x+px*3.70,y+27.78,z+pz*3.70);arch.rotation.y=Math.PI/2-a;g.add(arch);
  }
  cylinder(g,x,y+29.04,z,3.25,3.8,.48,trim,8);
  const brass=mat(0x796342,.78);
  cylinder(g,x,y+31.25,z,2.18,2.55,3.65,brass,8);
  for(let i=0;i<8;i++){const a=i*Math.PI/4+Math.PI/8,q=box(g,x+Math.cos(a)*2.22,y+31.3,z+Math.sin(a)*2.22,.12,1.85,1.05,recess);q.rotation.y=-a;}
  cylinder(g,x,y+33.3,z,1.8,2.58,.7,brass,8);cylinder(g,x,y+34.4,z,.9,1.75,1.5,trim,8);
 }else{
  cylinder(g,x,y+27,z,3.3,4.4,5,trim,8);
  cylinder(g,x,y+31.8,z,1.3,3.3,4.6,darkStone,16);
  cylinder(g,x,y+34.4,z,.9,1.3,.7,trim);
 }
 cylinder(g,x,y+36.3,z,.08,.1,3.7,hand,8);
}
function corniceTower(g,x,y,z,w){box(g,x,y,z,w,.7,w,trim);box(g,x,y+.52,z,w-.5,.34,w-.5,darkStone);}
// Body heights for the two short photographed buildings are approximate,
 // inferred from photo rectification and mapped front-edge width.
export const landmarkBodyHeights={'178407318':40,'178407325':30,'177998986':48,'178408820':14.1,'178408810':21.5,'177995050':48.8,...centralRowHeights,...southernHeights,...northernHeights};
const brick=mat(0x995744,.82),bankStone=mat(0xb9ad97,.86),roofSlate=mat(0x4d5b58,.72);
export function isDetailedLandmark(id){return Object.hasOwn(landmarkBodyHeights,id);}
function facadePanel(g,w,h,base,texture,offset=.25,uvRect=[0,0,1,1],bakedNight=false){
 if(!texture)return;
 const m=bakedNight?new THREE.MeshBasicMaterial({map:texture,alphaTest:.5,side:THREE.FrontSide,toneMapped:false}):new THREE.MeshStandardMaterial({map:texture,roughness:.88,metalness:0,color:0xffffff,alphaTest:.5,side:THREE.FrontSide});
 m.userData.fixedPhoto=true;
 const geo=new THREE.PlaneGeometry(w,h-base),uv=geo.attributes.uv;
 for(let i=0;i<uv.count;i++)uv.setXY(i,uvRect[0]+uv.getX(i)*(uvRect[2]-uvRect[0]),uvRect[1]+uv.getY(i)*(uvRect[3]-uvRect[1]));
 const mesh=new THREE.Mesh(geo,m);mesh.rotation.y=Math.PI/2;mesh.position.set(offset,(h+base)/2,0);g.add(mesh);
}
function capDome(g,x,y,z,r){
 cylinder(g,x,y+.45,z,r,r,.9,trim,32);
 const cap=new THREE.Mesh(new THREE.SphereGeometry(r,32,12,0,Math.PI*2,0,Math.PI/2),roofSlate);cap.scale.y=.34;cap.position.set(x,y+.9,z);g.add(cap);
 cylinder(g,x,y+.9+r*.34+.12,z,.12,.14,.45,hand,12);
}

function addCustomsPortico(g,w,maps){
 // Video-derived visible textures; the dimensions and coffered structure
 // remain an architectural estimate until the multi-view scale is aligned.
 const stoneMap=maps.column.clone();stoneMap.wrapS=THREE.RepeatWrapping;stoneMap.repeat.set(4,1);stoneMap.needsUpdate=true;
 const stoneMat=new THREE.MeshStandardMaterial({map:stoneMap,color:0xb6ac9c,roughness:.87});
 const ceilingMat=new THREE.MeshStandardMaterial({color:0x776e63,roughness:.92});
 const ceilingBeam=new THREE.MeshStandardMaterial({color:0x8e8375,roughness:.9});
 const metalMat=new THREE.MeshStandardMaterial({color:0x232423,roughness:.63,metalness:.55});
 const entranceHeight=7.15,entryWidth=11.2;
 for(let i=0;i<4;i++){
  const z=(i-1.5)*3.25,gc=new THREE.CylinderGeometry(.53,.59,8.35,112,1);
  const p=gc.attributes.position;
  for(let j=0;j<p.count;j++){
   const x=p.getX(j),zz=p.getZ(j),r=Math.hypot(x,zz);if(r<.01)continue;
   const a=Math.atan2(zz,x),f=1-.042*(.5+.5*Math.cos(20*a));p.setX(j,x*f);p.setZ(j,zz*f);
  }
  gc.computeVertexNormals();
  const c=new THREE.Mesh(gc,stoneMat);c.position.set(1.68,4.175,z);c.castShadow=true;c.receiveShadow=true;g.add(c);
  cylinder(g,1.68,8.38,z,.77,.63,.24,stoneMat,32);box(g,1.68,8.53,z,1.57,.2,1.57,stoneMat);
 }
 for(let i=0;i<3;i++){
  const z=(i-1)*3.25;
  const material=new THREE.MeshStandardMaterial({map:maps.gates[i],roughness:.83});material.userData.fixedPhoto=true;
  const panel=new THREE.Mesh(new THREE.PlaneGeometry(2.35,entranceHeight),material);panel.rotation.y=Math.PI/2;panel.position.set(.48,entranceHeight/2,z);g.add(panel);panel.receiveShadow=true;
  // Gate frame and the raised metal edges provide depth at close distance;
  // inscriptions and fine lattice detail stay in the actual photograph.
  for(const dz of [-1.15,1.15])box(g,.55,1.83,z+dz,.11,3.66,.075,metalMat);
  for(const y of [.07,1.84,3.64])box(g,.55,y,z,.12,.075,2.35,metalMat);
 }
 // Subdivide the actual recessed portico's ceiling, with a modest depth.
 box(g,1.05,8.7,0,2.5,.3,entryWidth,ceilingMat);
 for(let i=-4;i<=4;i++)box(g,1.05,8.45,i*1.28,2.45,.18,.14,ceilingBeam);
 for(const x of [.27,1.08,1.89])box(g,x,8.45,0,.13,.18,entryWidth,ceilingBeam);
 for(const z of [-3.25,0,3.25]){
  cylinder(g,1.0,8.25,z,.045,.045,.3,metalMat,12);
  const lamp=new THREE.Mesh(new THREE.SphereGeometry(.20,16,12),cream);lamp.scale.y=.48;lamp.position.set(1,8.04,z);g.add(lamp);
 }
 const pavement=maps.paving.clone();pavement.wrapS=pavement.wrapT=THREE.RepeatWrapping;pavement.repeat.set(8,3);pavement.needsUpdate=true;
 const slab=new THREE.Mesh(new THREE.PlaneGeometry(entryWidth+4,7.4),new THREE.MeshStandardMaterial({map:pavement,roughness:.93}));slab.rotation.set(-Math.PI/2,0,Math.PI/2);slab.position.set(4.25,.025,0);slab.receiveShadow=true;g.add(slab);
}

function addExtendedLandmark(scene,b,night,facadeMaps){
 const e=frontEdge(b.ring);if(!e)return;
 const g=new THREE.Group();scene.add(g);g.position.set(e.x,0,e.z);g.rotation.y=e.angle;
 const w=e.len,id=b.id,body=landmarkBodyHeights[id];
 const merchants=id==='178408820',telegraph=id==='178408810',bank=id==='177995050';
 const tex=night?(telegraph?facadeMaps?.telegraphNight:bank?facadeMaps?.bankNight:null):merchants?facadeMaps?.merchants:telegraph?facadeMaps?.telegraph:facadeMaps?.bank;
 if(merchants){
  // Three-storey red brick frontage with paired triangular pediments.
  box(g,.08,body/2,0,.19,body,w,brick);
  for(let f=0;f<3;f++)for(let i=0;i<6;i++)window(g,-w/2+(i+.5)*w/6,2.6+4.15*f,w*.092,2.6,f===0);
  if(tex)facadePanel(g,w,body,1.1,tex,.65,[0,0,1,1],night);
  cornice(g,body-.35,w);
  for(const z of [-w*.34,w*.34])pediment(g,.3,z,body-.12,w*.29,1.8);
  box(g,-5,body+.7,0,10,1.4,w*.88,roofSlate);
 } else if(telegraph){
  box(g,.06,body/2,0,.16,body,w,bankStone);
  for(let f=0;f<4;f++)for(let i=0;i<7;i++)window(g,-w/2+(i+.5)*w/7,3+f*4.7,w*.085,3.1,f===0);
  if(tex)facadePanel(g,w,body,1.1,tex,.65,[0,0,1,1],night);
  cornice(g,body-.3,w);
  for(const z of [-w*.34,w*.34]){box(g,-2,body+.5,z,4.1,1,w*.25,trim);capDome(g,-2,body+.95,z,w*.135);}
 }else if(bank){
  // Owner's archive records 227 ft (69.19 m) architectural height.
  // Approximate stepped central tower, actual polygon lower body.
  const centralWidth=w*.69,top=65.4,measured=!night&&facadeMaps?.promenadeArchitecture;
  box(g,.10,body/2,0,.18,body,w,bankStone);
  if(!measured){box(g,-7.6,51.2,-w*.12,15.2,4.8,w*.74,bankStone);
  box(g,-8,(body+top)/2,0,16,top-body,centralWidth,bankStone);}
  for(let f=0;f<15;f++)for(let i=0;i<5;i++){
   const z=-w/2+(i+.5)*w/5,y=3.3+f*4.05;
   if(y>body&&(measured||Math.abs(z)>centralWidth*.4))continue;
   if(y<16&&Math.abs(z)<w*.28)continue;
   window(g,z,y,Math.min(w*.1,2.25),2.4);
  }
  for(const z of [-w*.23,0,w*.23])box(g,.31,measured?25:32.8,z,.42,measured?45:59.0,.22,trim);
  box(g,.9,5.4,0,2.0,10.6,w*.61,bankStone);
  box(g,1.96,3.9,0,.08,6.5,w*.30,recess);
  if(tex){
   // Pulse-free local photo mapping on the front face, with transparent
   // stepped silhouette and masked/mirrored lamp occlusions.
   const split=(10.6-.65)/(65.9-.65);
   facadePanel(g,w,measured?body:65.9,10.6,tex,.65,[0,split,1,measured?(body-.65)/(65.9-.65):1],night);
   facadePanel(g,w,10.6,.65,tex,.65,[0,0,1,split],night);
   facadePanel(g,w*.61,10.6,.65,tex,2.12,[.195,0,.805,split],night);
  }
  if(measured)addMeasuredBankUpper(scene,g,measured);else{box(g,-7,65.8,0,16.5,.8,centralWidth+1.1,trim);
  const cap=new THREE.Mesh(new THREE.CylinderGeometry(centralWidth*.39,centralWidth*.58,2.9,4),roofSlate);cap.rotation.y=Math.PI/4;cap.scale.x=1.1;cap.position.set(-7,67.65,0);g.add(cap);}
 }
 return g;
}
export function addLandmark(scene,b,stone,night=false,facadeMaps=null){
 if(Object.hasOwn(northernHeights,b.id))return addNorthernLandmark(scene,b,frontEdge(b.ring),night,facadeMaps);
 if(Object.hasOwn(southernHeights,b.id))return addSouthernLandmark(scene,b,frontEdge(b.ring),night,facadeMaps);
 if(Object.hasOwn(centralRowHeights,b.id))return addCentralRow(scene,b,frontEdge(b.ring),night,facadeMaps);
 if(['178408820','178408810','177995050'].includes(b.id))return addExtendedLandmark(scene,b,night,facadeMaps);
 if(night){
  trim.emissive.setHex(0xe2aa69);trim.emissiveIntensity=.2;
  recess.emissive.setHex(0x72512a);recess.emissiveIntensity=.38;
  darkStone.emissive.setHex(0xc18b4c);darkStone.emissiveIntensity=.16;
  cream.emissive.setHex(0xffd69b);cream.emissiveIntensity=1.1;
  copper.emissive.setHex(0x184f43);copper.emissiveIntensity=.45;
 }

 const e=frontEdge(b.ring);if(!e)return;
 const g=new THREE.Group();g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 const w=e.len,customs=b.id==='178407318',hsbc=b.id==='178407325';
 const height=landmarkBodyHeights[b.id];
 plane(g,w,height,stone);
 const nightMaps=facadeMaps?.iconicNight;
 const photo=night?nightMaps?.[customs?'customs-night-body':hsbc?'hsbc-night-body':'peace-night-body']:(customs?facadeMaps?.customs:hsbc?facadeMaps?.hsbc:facadeMaps?.peace);
 const textureBase=.7;
 if(photo){
  const material=night?new THREE.MeshBasicMaterial({map:photo,toneMapped:false,alphaTest:.4}):new THREE.MeshStandardMaterial({map:photo,roughness:.88,metalness:0,color:0xffffff});
  material.userData.fixedPhoto=true;
  const panel=new THREE.Mesh(new THREE.PlaneGeometry(w,height-textureBase),material);panel.rotation.y=Math.PI/2;panel.position.set(.2,(height+textureBase)/2,0);g.add(panel);
 }
 const bays=customs?7:hsbc?17:7,spacing=w/bays;
 const floors=customs?7:hsbc?6:9,base=customs?7:hsbc?5:6;
 for(let i=0;i<bays;i++){const z=-w/2+(i+.5)*spacing;
  for(let f=0;f<floors;f++){
   const y=base+((height-base-4)/floors)*(f+.45);
   if(!photo||y<textureBase-.8)window(g,z,y,spacing*(customs?.47:hsbc?.42:.52),Math.min(3.5,(height-base-4)/floors*.62),f===0&&!hsbc);
  }
  if(!photo&&(!hsbc||i<5||i>11))box(g,.37,(height+base)/2,-w/2+i*spacing,.47,height-base-.6,.42,trim);
 }
 const portico=customs&&facadeMaps?.customsPortico;
 if(!portico&&!(hsbc&&photo)){cornice(g,base-1,w);box(g,.35,1.1,0,.7,2.2,w,trim);}
 else if(hsbc&&photo){box(g,.24,.33,0,.48,.66,w,new THREE.MeshStandardMaterial({color:0x8b8174,roughness:.94}));}
 else{
  // The original full-width base obstructs the actual Custom House gates.
  const side=(w-12)/2;
  for(const z of [-(6+side/2),6+side/2]){
   box(g,.24,.33,z,.48,.66,side,new THREE.MeshStandardMaterial({color:0x8b8174,roughness:.94}));
  }
 }
 cornice(g,height-2.5,w);cornice(g,height,w);
 if(customs){
   if(portico)addCustomsPortico(g,w,facadeMaps.customsPortico);
   else {for(let i=0;i<4;i++)column(g,(i-1.5)*3.25,1,8,0.66,1.7);
    box(g,1.1,9.5,0,3.1,.8,13.5,trim);box(g,.39,3.7,0,.11,5,4.3,recess);}
   // 79.2 m total architectural height, 5.4 m clock face.
   box(g,photo?-10:-9,35,0,19,10,22,darkStone);
   clockTower(g,-9,40,0,night?nightMaps:null,!night?facadeMaps?.dayLandmark2022:null);
 }else if(hsbc){
   const centerWidth=w*(photo?.235:.35);
   for(let i=0;i<6;i++)column(g,(i-2.5)*centerWidth/6,photo?8:5,photo?14:16,.75,1.4);
   cornice(g,22,centerWidth+2,2);
   if(!photo)pediment(g,1.1,0,22.4,centerWidth+2,4.0);
   box(g,photo?-12.0:-11,32,0,23,4,23,darkStone);
   const crownPhoto=night?nightMaps?.['hsbc-night-crown']:facadeMaps?.hsbcCrown;
   if(photo&&crownPhoto){const crownMat=night?new THREE.MeshBasicMaterial({map:crownPhoto,alphaTest:.4,toneMapped:false}):new THREE.MeshStandardMaterial({map:crownPhoto,roughness:.88});crownMat.userData.fixedPhoto=true;const panel=new THREE.Mesh(new THREE.PlaneGeometry(w*.17,5.8),crownMat);panel.rotation.y=Math.PI/2;panel.position.set(.65,32.9,0);g.add(panel);}

   if(!night&&facadeMaps?.dayLandmark2022)photoDome(g,-11,0,facadeMaps.dayLandmark2022);else dome(g,-11,34,0,10.2,night&&!!nightMaps?.['hsbc-night-body']);
 }else{
   if(!night&&facadeMaps?.promenadeArchitecture)addPeaceNorth(scene,g,facadeMaps.promenadeArchitecture,height);
   if(nightMaps?.['peace-night-south']&&night){
    const a=new THREE.Vector2(-210.33,-117.8),b=new THREE.Vector2(-79.67,-144.62),d=b.clone().sub(a),len=d.length(),dir=d.normalize(),normal=new THREE.Vector2(-dir.y,dir.x),width=len*.84;
    const mat=new THREE.MeshBasicMaterial({map:nightMaps['peace-night-south'],alphaTest:.4,toneMapped:false,side:THREE.DoubleSide});mat.userData.fixedPhoto=true;
    const panel=new THREE.Mesh(new THREE.PlaneGeometry(width,height),mat),center=b.clone().addScaledVector(dir,-width/2).addScaledVector(normal,.35);panel.position.set(center.x,height/2,center.y);panel.rotation.y=Math.atan2(normal.x,normal.y);scene.add(panel);g.attach(panel);
   }
   if(!photo)for(let i=-1;i<=1;i++)window(g,i*5.2,3.3,3.25,4.8,true);
   for(let j=0;j<3;j++)box(g,-8,48+3*j,0,22-4*j,3.4,22-4*j,trim);
   if(night&&nightMaps?.['peace-night-crown']){
    for(const [a,key] of [[0,'peace-night-crown'],[-Math.PI/2,'peace-night-crown-south']]){
     const m=new THREE.MeshBasicMaterial({map:nightMaps[key],alphaTest:.35,toneMapped:false,side:THREE.DoubleSide});m.userData.fixedPhoto=true;
     const o=new THREE.Mesh(new THREE.PlaneGeometry(22,10),m);o.rotation.y=Math.PI/2+a;o.position.set(-8+Math.cos(a)*11.22,52.4,-Math.sin(a)*11.22);g.add(o);
    }
   }
   const roofMaterial=!night&&facadeMaps?.promenadeArchitecture?new THREE.MeshStandardMaterial({map:facadeMaps.promenadeArchitecture['peace-copper-2015'],roughness:.72,color:0xffffff}):copper;
   const p=new THREE.Mesh(new THREE.ConeGeometry(10.4,16,4),roofMaterial);p.position.set(-8,65,0);p.rotation.y=Math.PI/4;g.add(p);
   box(g,-8,74.5,0,3.6,3,3.6,darkStone);cylinder(g,-8,77.7,0,.06,.06,3.4,hand,8);
 }
  if(night&&photo&&(customs||hsbc)){
   const projectMat=new THREE.MeshBasicMaterial({map:photo,toneMapped:false,alphaTest:.35,side:THREE.DoubleSide});projectMat.userData.fixedPhoto=true;
   g.updateMatrixWorld(true);const inv=g.matrixWorld.clone().invert(),local=new THREE.Vector3();
   g.traverse(o=>{if(!o.isMesh||o.material?.userData?.fixedPhoto)return;const m=inv.clone().multiply(o.matrixWorld),bb=new THREE.Box3().setFromBufferAttribute(o.geometry.attributes.position).applyMatrix4(m);if(bb.max.x<.01||bb.min.y<-.05||bb.max.y>height+.15)return;
    const geo=o.geometry.clone(),pos=geo.attributes.position,uv=new Float32Array(pos.count*2);
    for(let i=0;i<pos.count;i++){local.fromBufferAttribute(pos,i).applyMatrix4(m);uv[i*2]=THREE.MathUtils.clamp(.5-local.z/w,0,1);uv[i*2+1]=THREE.MathUtils.clamp((local.y-textureBase)/(height-textureBase),0,1);}
    geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));o.geometry=geo;o.material=projectMat;
   });
  }
  return g;
}
