import * as THREE from 'three';
import {assetUrl} from './assets.js';
// 198.9 m total from CTBUH, 50-storey office tower. The tiers and individual
// crown dimensions are photograph-informed approximate geometry.
export const bundCenterId='ovt-84cb5149-611f-4985-b284-d4579d593c69';
export async function loadBundCenterTexture(){
 const t=await new THREE.TextureLoader().loadAsync(assetUrl('facades/bund-center-shaft-2015.webp'));
 t.wrapS=t.wrapT=THREE.RepeatWrapping;t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;return t;
}
export function makeBundCenter(record,texture,night=false){
 const center=record.ring.reduce((a,[x,z])=>[a[0]+x/record.ring.length,a[1]+z/record.ring.length],[0,0]);
 const g=new THREE.Group();g.position.set(center[0],0,center[1]);const a=record.ring[0],b=record.ring[1];g.rotation.y=Math.atan2(-(b[1]-a[1]),b[0]-a[0]);
 const wall=new THREE.MeshStandardMaterial({map:texture,color:0xffffff,roughness:.78,metalness:.08,emissiveMap:night?texture:null,emissive:night?0x8896c4:0,emissiveIntensity:night?.11:0});
 const stone=new THREE.MeshStandardMaterial({color:0xb8b9b5,roughness:.83,emissive:night?0xa4acbe:0,emissiveIntensity:night?.06:0});
 const glass=new THREE.MeshStandardMaterial({color:0x334957,roughness:.35,metalness:.38,emissive:night?0x5497cf:0,emissiveIntensity:night?.32:0});
 const metal=new THREE.MeshStandardMaterial({color:0xc1c6c7,roughness:.46,metalness:.42,emissive:night?0xadc9e3:0,emissiveIntensity:night?.45:0});
 function block(w,h,d,x,y,z,m=wall){
  const geo=new THREE.BoxGeometry(w,h,d);if(m===wall){const uv=geo.attributes.uv;for(let i=0;i<uv.count;i++){const s=i<8?d/12:w/12;uv.setXY(i,uv.getX(i)*s,uv.getY(i)*Math.max(1,h/16));}}
  const o=new THREE.Mesh(geo,m);o.position.set(x,y,z);o.receiveShadow=true;g.add(o);return o;
 }
 const layers=[
  [43,47,0,142],[37.5,41.5,142,152],[31.5,35.5,152,163],[26,29,163,173]
 ];
 for(const [w,d,y0,y1] of layers)block(w,y1-y0,d,0,(y0+y1)/2,0);
 // Broad subordinate white piers and recessed dark strips on each elevation.
 for(let j=0;j<4;j++){
  const angle=j*Math.PI/2,cos=Math.cos(angle),sin=Math.sin(angle),side=j%2?23.5:21.5;
  for(const dx of [-.34,-.14,.14,.34]){
   const r=side-.15,width=side*2,offset=dx*width;
   const p=new THREE.Vector3(r*cos+offset*sin,79,r*sin-offset*cos);
   const o=block(.75,126,1.35,p.x,p.y,p.z,stone);o.rotation.y=-angle;
  }
  for(const offset of [-.34,.34]){
   const r=side-.6,w=side*2*offset;const p=new THREE.Vector3(r*cos+w*sin,145.4,r*sin-w*cos);
   const o=block(3.6,10.4,5.1,p.x,p.y,p.z,wall);o.rotation.y=-angle;
  }
 }
 const drum=new THREE.Mesh(new THREE.CylinderGeometry(14.8,15.5,13,40),glass);drum.position.y=176.5;g.add(drum);
 const ring0=new THREE.Mesh(new THREE.TorusGeometry(15.4,.65,6,56),metal);ring0.rotation.x=Math.PI/2;ring0.position.y=170.5;g.add(ring0);
 const ring1=new THREE.Mesh(new THREE.TorusGeometry(15.35,.7,6,56),metal);ring1.rotation.x=Math.PI/2;ring1.position.y=183;g.add(ring1);
 for(let i=0;i<24;i++){
  const a=i*Math.PI*2/24,x=15.1*Math.cos(a),z=15.1*Math.sin(a);const o=new THREE.Mesh(new THREE.CylinderGeometry(.36,.46,12.5,8),metal);o.position.set(x,176.5,z);g.add(o);
 }
 // Open metal lotus petal outlines with true radial volume, not billboard.
 // The furthest tip locks the model to published architectural height.
 for(let i=0;i<16;i++){
  const a=i*Math.PI*2/16,rad=(r,y,t=0)=>new THREE.Vector3(Math.cos(a)*r+Math.sin(a)*t,y,Math.sin(a)*r-Math.cos(a)*t);
  const left=rad(14.7,181,-2.6),right=rad(14.7,181,2.6),tip=rad(24.5,198.9-.24);
  const c1=new THREE.CubicBezierCurve3(left,rad(15.5,188,-5.0),rad(20.6,197,-4.5),tip);
  const c2=new THREE.CubicBezierCurve3(tip,rad(20.6,197,4.5),rad(15.5,188,5.0),right);
  for(const c of [c1,c2])g.add(new THREE.Mesh(new THREE.TubeGeometry(c,10,.23,6,false),metal));
  const middle=new THREE.CubicBezierCurve3(rad(15,181,0),rad(16,188,0),rad(22,197,0),tip);
  g.add(new THREE.Mesh(new THREE.TubeGeometry(middle,9,.16,5,false),metal));
 }
 return g;
}
