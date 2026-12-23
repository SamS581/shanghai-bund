// Distinct photo-informed buildings along the central Bund. Dimensions other
// than the mapped frontage are visual estimates, not surveyed architecture.
import * as THREE from 'three';
import neuralRelief from '../data/reconstruction/neural-front-depth.json' with {type:'json'};
const params={
 '178405872':{key:'communications',body:23.5,total:30.8,floors:6,bays:6,color:0xb9a57e,crown:'step',cols:[.44,.55],columnDepth:.24},
 '178405875':{key:'russo',body:18.5,total:18.5,floors:3,bays:5,color:0xb8aa94,crown:'pediments',cols:[.36,.61],columnDepth:.4},
 '1196704496':{key:'taiwan',body:24,total:24,floors:4,bays:4,color:0xc5c0ab,crown:'flat',cols:[.12,.35,.65,.90],columnDepth:.62},
 '1196704497':{key:'daily-news',body:33.5,total:33.5,floors:8,bays:5,color:0xb5b1a6,crown:'pavilions',cols:[.12,.3,.7,.88],columnDepth:.30},
 '1196704498':{key:'chartered',body:22.2,total:26.3,floors:5,bays:5,color:0xc7c0ae,crown:'central',cols:[.42,.58],columnDepth:.62},
 '177998982':{key:'palace',body:28,total:28,floors:6,bays:4,color:0xaf7657,crown:'palace',cols:[.13,.50,.86],columnDepth:.27},
 '177993356':{key:'yokohama',body:32,total:32,floors:7,bays:5,color:0xc9c1b2,crown:'parapet',cols:[.40,.58],columnDepth:.72}
};
export const centralRowHeights=Object.fromEntries(Object.entries(params).map(([k,v])=>[k,v.body]));
export const centralRowKeys=Object.values(params).map(p=>p.key);
const cube=new THREE.BoxGeometry(1,1,1);const mat=(color,roughness=.8)=>new THREE.MeshStandardMaterial({color,roughness});
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);g.add(o);return o;}
function roof(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(new THREE.CylinderGeometry(.46,.63,h,4),m);o.rotation.y=Math.PI/4;o.scale.set(w,1,d);o.position.set(x,y,z);g.add(o);}
export function addCentralRow(scene,b,edge,night,facadeMaps){
 const p=params[b.id];if(!p||!edge)return;
 const g=new THREE.Group();g.position.set(edge.x,0,edge.z);g.rotation.y=edge.angle;scene.add(g);
 const w=edge.len,h=p.body,stone=mat(p.color),trim=mat(0xd2c5a9),shadow=mat(0x35404a),cap=mat(0x58746b);
 if(night){stone.emissive.setHex(0x9f7742);stone.emissiveIntensity=.22;trim.emissive.setHex(0xcba373);trim.emissiveIntensity=.25;shadow.emissive.setHex(0x9c713b);shadow.emissiveIntensity=.2;}
 box(g,.03,h/2,0,.16,h,w,stone);
 const photo=night?facadeMaps?.centralNight?.[p.key]:facadeMaps?.central?.[p.key];
 // Specific cornice rhythm and upright masses. With an actual wall map these
 // profiles are shallow; their photographic surface is displaced coherently.
 for(let f=1;f<p.floors;f++){
  const y=h*f/p.floors;
  box(g,.14,y,0,.34,.16,w+.12,trim);
 }
 if(!photo)for(let f=0;f<p.floors;f++)for(let j=0;j<p.bays;j++){
  const y=h*(f+.52)/p.floors,z=w*((j+.5)/p.bays-.5);
  box(g,.19,y,z,.16,h/p.floors*.66,w/p.bays*.57,trim);
  box(g,.29,y,z,.18,h/p.floors*.56,w/p.bays*.46,shadow);
 }
 if(p.crown==='step'){
  for(const [height,width] of [[2.8,.48],[5.0,.27],[7.3,.08]])box(g,-2,h+height/2,0,4,height,w*width,stone);
  for(const z of [-w*.37,w*.37])box(g,-1.5,h+.9,z,3,1.8,w*.15,stone);
 }else if(p.crown==='central'){
  box(g,-3.2,h+(p.total-h)/2,0,6.4,p.total-h,w*.60,stone);
  box(g,-3.2,p.total+.2,0,6.4,.4,w*.65,trim);
 }else if(p.crown==='pavilions'){
  for(const z of [-w*.34,w*.34]){
   box(g,-2,h+1.65,z,4,3.3,w*.25,stone);
   box(g,-2,h+3.55,z,4.6,.5,w*.29,trim);
   roof(g,-2,h+4.05,z,4,.8,w*.26,cap);if(night&&facadeMaps?.dailyNewsPavilion){const m=new THREE.MeshBasicMaterial({map:facadeMaps.dailyNewsPavilion,alphaTest:.4,side:THREE.DoubleSide,toneMapped:false});m.userData.fixedPhoto=true;const o=new THREE.Mesh(new THREE.PlaneGeometry(w*.29,4.5),m);o.rotation.y=Math.PI/2;o.position.set(.18,h+2.25,z);g.add(o);}
  }
 }else if(p.crown==='palace'){
  const z=-w*.37;
  const o=new THREE.Mesh(new THREE.CylinderGeometry(2.1,2.5,3.9,8),stone);o.position.set(-1.7,h+1.95,z);g.add(o);
  const top=new THREE.Mesh(new THREE.ConeGeometry(2.4,1.6,8),cap);top.position.set(-1.7,h+4.7,z);g.add(top);
  box(g,-1.5,h+.9,w*.28,3,1.8,w*.21,stone);roof(g,-1.5,h+2.1,w*.28,3,.6,w*.22,cap);
 }else if(p.crown==='pediments'){
  for(const z of [-w*.34,0,w*.34]){box(g,-1.6,h+.55,z,3.2,1.1,w*.14,stone);roof(g,-1.6,h+1.5,z,3.2,.8,w*.16,trim);}
 }else if(p.crown==='parapet'){
  for(let i=0;i<11;i++)box(g,-.8,h+.38,w*((i+.5)/11-.5),1.6,.76,w/11*.55,trim);
 }
 if(photo){
  const material=night?new THREE.MeshBasicMaterial({map:photo,alphaTest:.45,side:THREE.FrontSide,toneMapped:false}):new THREE.MeshStandardMaterial({map:photo,color:0xffffff,roughness:.88,metalness:0,emissive:0xffffff,emissiveMap:photo,emissiveIntensity:.12,alphaTest:.45,side:THREE.FrontSide});
  material.userData.fixedPhoto=true;
  const base=.65,geo=new THREE.PlaneGeometry(w,p.total-base,72,90),pos=geo.attributes.position,uv=geo.attributes.uv;
  const predicted=facadeMaps?.neuralRelief?neuralRelief.fronts[b.id]:null;
  const raw=predicted?Uint8Array.from(atob(predicted.depthMM),c=>c.charCodeAt(0)):null;const dv=raw?new DataView(raw.buffer):null;
  for(let i=0;i<pos.count;i++){
   const u=uv.getX(i),v=uv.getY(i);
   if(dv){pos.setZ(i,dv.getInt16(i*2,true)/1000);continue;}
   // Photo-informed approximate column and floor relief, not neural or
   // measured depth. Keep the photograph registered on a single surface.
   let d=0;const windowBand=THREE.MathUtils.smoothstep(v,.18,.25)*(1-THREE.MathUtils.smoothstep(v,.74,.86));
   for(const col of p.cols)d+=p.columnDepth*Math.exp(-(((u-col)/.027)**2))*windowBand;
   for(let j=1;j<p.floors;j++)d+=.10*Math.exp(-(((v-j/p.floors)/.006)**2));
   pos.setZ(i,d);
  }
  geo.computeVertexNormals();const mesh=new THREE.Mesh(geo,material);mesh.rotation.y=Math.PI/2;mesh.position.set(predicted?.50:.38,(p.total+base)/2,0);g.add(mesh);
 }
 if(!night&&p.key==='taiwan'&&facadeMaps?.taiwanSouth){
  let e=null;
  for(let i=0;i<b.ring.length;i++){let a=b.ring[i],b2=b.ring[(i+1)%b.ring.length];if(a[0]>b2[0])[a,b2]=[b2,a];
   const dx=b2[0]-a[0],dz=b2[1]-a[1],len=Math.hypot(dx,dz);if(len<8||dx/len<.8)continue;
   const x=(a[0]+b2[0])/2,z=(a[1]+b2[1])/2,score=z+len*.15;
   if(!e||score>e.score)e={x,z,len,dx:dx/len,dz:dz/len,score};
  }
  if(e){const sideMat=new THREE.MeshStandardMaterial({map:facadeMaps.taiwanSouth,roughness:.88,emissive:0xffffff,emissiveMap:facadeMaps.taiwanSouth,emissiveIntensity:.10,alphaTest:.4});
   sideMat.userData.fixedPhoto=true;const side=new THREE.Mesh(new THREE.PlaneGeometry(e.len*.66,h-.7),sideMat);
   side.rotation.y=Math.atan2(-e.dz,e.dx);
   side.position.set(e.x+e.dx*e.len*.16-e.dz*.12,(h+.7)/2,e.z+e.dz*e.len*.16+e.dx*.12);scene.add(side);
  }
 }
 return g;
}
