import * as THREE from 'three';
import {assetUrl} from './assets.js';
import reliefData from '../data/reconstruction/no6-relief.json' with {type:'json'};
export const southernHeights={'178408827':16.2,'178408821':23.4,'178408816':25.9};
const cube=new THREE.BoxGeometry(1,1,1);
const mat=(c,r=.82)=>new THREE.MeshStandardMaterial({color:c,roughness:r});
const stone=mat(0xb9b8ae),trim=mat(0xd1ccc0),slate=mat(0x3e4444),recess=mat(0x2b353b,.6),copper=mat(0x747e72,.5);
function box(g,x,y,z,w,h,d,m){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=true;o.receiveShadow=true;g.add(o);return o;}
function cyl(g,x,y,z,r1,r2,h,m,n=12){const o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,n),m);o.position.set(x,y,z);o.castShadow=true;o.receiveShadow=true;g.add(o);return o;}
export async function loadSouthernLandmarks(){
 const names=['no6-gothic-front','no5-nissin-front','no3-union-east','no3-union-north','no3-union-corner'],loader=new THREE.TextureLoader();
 const textures=await Promise.all(names.map(n=>loader.loadAsync(assetUrl('facades/'+n+'.webp'))));for(const t of textures){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 const bytes=Uint8Array.from(atob(reliefData.valuesGzipCM),c=>c.charCodeAt(0));const raw=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
 return {textures:Object.fromEntries(names.map((k,i)=>[k,textures[i]])),relief:new Int8Array(raw),reliefData};
}
function photoMaterial(tex){const m=new THREE.MeshStandardMaterial({map:tex,color:0xffffff,roughness:.92,alphaTest:.32,side:THREE.DoubleSide});m.userData.fixedPhoto=true;return m;}
function panel(g,w,h,tex,relief=null){
 if(!tex)return;
 if(!relief){const o=new THREE.Mesh(new THREE.PlaneGeometry(w,h),photoMaterial(tex));o.rotation.y=Math.PI/2;o.position.set(.23,h/2,0);o.receiveShadow=true;g.add(o);return;}
 const W=relief.reliefData.width,H=relief.reliefData.height,values=relief.relief,pos=[],uv=[],ix=[];
 // Measured relative surface detail is placed on the photo panel;
 // an outward base offset preserves relief recesses ahead of the city body.
 const cols=W,rows=Math.round(h/.2)+1;
 for(let i=0;i<rows;i++)for(let j=0;j<cols;j++){
  const y=i/(rows-1)*h,z=j/(cols-1)*w-w/2,ry=Math.min(H-1,Math.round(y/relief.reliefData.top*(H-1))),v=y<=relief.reliefData.top?values[ry*W+j]*.01:0;
  pos.push(.24+v,y,z);uv.push(1-j/(cols-1),i/(rows-1));
  if(i&&j){const a=(i-1)*cols+j-1,b=a+1,c=i*cols+j-1,d=c+1;ix.push(a,c,b,b,c,d);}
 }
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ix);geo.computeVertexNormals();const mesh=new THREE.Mesh(geo,photoMaterial(tex));mesh.receiveShadow=true;mesh.castShadow=false;g.add(mesh);
}
function gable(g,z,w,base,peak,depth,material=stone){
 const shape=new THREE.Shape();shape.moveTo(-w/2,base);shape.lineTo(w/2,base);shape.lineTo(0,peak);shape.closePath();const geo=new THREE.ExtrudeGeometry(shape,{depth,bevelEnabled:false});const m=new THREE.Mesh(geo,material);m.position.set(-depth-.12,0,z);m.rotation.y=Math.PI/2;m.castShadow=true;m.receiveShadow=true;g.add(m);
}
function pitched(g,w,base,peak,depth){
 const geom=new THREE.BufferGeometry();const v=[-.2,base,-w/2,-.2,base,w/2,-depth*.55,peak,-w/2,-depth*.55,peak,w/2,-depth,base,-w/2,-depth,base,w/2];geom.setAttribute('position',new THREE.Float32BufferAttribute(v,3));geom.setIndex([0,2,1,1,2,3,2,4,3,3,4,5]);geom.setAttribute('uv',new THREE.Float32BufferAttribute([0,0,1,0,0,.5,1,.5,0,1,1,1],2));geom.computeVertexNormals();const o=new THREE.Mesh(geom,slate);o.material.side=THREE.DoubleSide;o.castShadow=true;o.receiveShadow=true;g.add(o);
}
function lowerArches(g,w,count,base=.12){
 box(g,.15,.28,0,.4,.55,w,trim);const spacing=w/count;
 for(let j=0;j<count;j++){const z=-w/2+(j+.5)*spacing;box(g,.24,base+.95,z,.15,1.9,spacing*.56,recess);}
}
function worldPanel(g,a,b,height,tex,limit){
 if(!tex)return;
 const dx=b[0]-a[0],dz=b[1]-a[1],len=Math.hypot(dx,dz),w=Math.min(limit??len,len),tx=dx/len,tz=dz/len;
 // Segment supplied clockwise from NE corner toward the rear: outward
 // normal is the left-hand perpendicular on the north side.
 const nx=-tz,nz=tx,plane=new THREE.Mesh(new THREE.PlaneGeometry(w,height),photoMaterial(tex));plane.position.set(a[0]+tx*w/2+nx*.25,height/2,a[1]+tz*w/2+nz*.25);plane.rotation.y=Math.atan2(nx,nz);plane.receiveShadow=true;g.add(plane);
}
export function addSouthernLandmark(scene,b,e,night,facadeMaps){
 if(!e||facadeMaps?.southernEnabled===false)return null;
 const sources=facadeMaps?.southern,tex=sources?.textures??{},g=new THREE.Group(),w=e.len;g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 const h=southernHeights[b.id];
 if(b.id==='178408827'){
  // The 1907 Gothic bank has five distinctive roof gables and pinnacles.
  pitched(g,w,h,20.8,11.5);
  for(const [fraction,width,peak] of [[-.40,.14,20.1],[-.22,.15,20.7],[0,.29,24.5],[.22,.15,20.7],[.40,.14,20.3]])gable(g,w*fraction,w*width,h,peak,3.2,stone);
  for(const f of [-.493,-.285,.07,.49]){cyl(g,-.17,h+1.55,w*f,.21,.30,3.1,trim,8);cyl(g,-.17,h+3.5,w*f,0,.24,.85,trim,8);}
  lowerArches(g,w,10);panel(g,w,24.5,tex['no6-gothic-front'],sources);
 }else if(b.id==='178408821'){
  pitched(g,w,h,26.4,8);
  gable(g,-w*.28,w*.41,h,27.5,3.0);gable(g,w*.28,w*.41,h,27.5,3.0);
  box(g,.22,22.8,0,.65,.55,w,trim);lowerArches(g,w,6);panel(g,w,27.5,tex['no5-nissin-front']);
 }else{
  box(g,.2,h-.2,0,.6,.45,w,trim);lowerArches(g,w,7);panel(g,w,h,tex['no3-union-east']);
  // Distinctive corner turret at the independently mapped north-east corner.
  const world=new THREE.Group();scene.add(world);g.attach(world); // retain world coordinates
  worldPanel(world,[37.06,381.0],[-22.17,401.93],h,tex['no3-union-north'],29.5);
  // chamfer panel; its facing direction is set directly toward the street.
  if(tex['no3-union-corner']){const corner=new THREE.Mesh(new THREE.PlaneGeometry(7.2,h),photoMaterial(tex['no3-union-corner']));corner.position.set(40.85,h/2,381.34);corner.rotation.y=Math.PI*.56;corner.receiveShadow=true;world.add(corner);}
  const tx=41.0,tz=383.1;cyl(world,tx,27.1,tz,2.35,2.8,2.4,stone,8);cyl(world,tx,30.7,tz,1.85,2.1,6.2,trim,8);
  for(let i=0;i<8;i++){const a=i*Math.PI/4;cyl(world,tx+Math.cos(a)*1.78,30.6,tz+Math.sin(a)*1.78,.16,.18,4.6,stone,9);}
  cyl(world,tx,34.5,tz,1.95,1.95,1.05,stone,12);cyl(world,tx,36.2,tz,.65,1.75,2.35,copper,16);cyl(world,tx,37.6,tz,.12,.32,1.0,stone,10);cyl(world,tx,39.0,tz,.035,.035,1.9,slate,6);
 }
 return g;
}
