import * as THREE from 'three';
import baseMeta from '../data/reconstruction/mapillary-route.json' with {type:'json'};
import southMeta from '../data/reconstruction/mapillary-route-south.json' with {type:'json'};
import farSouthMeta from '../data/reconstruction/mapillary-route-far-south.json' with {type:'json'};
import nextSouthMeta from '../data/reconstruction/mapillary-route-286.json' with {type:'json'};
import mergedNorthForegroundMeta from '../data/reconstruction/mapillary-384-merged-gaussian-browser.json' with {type:'json'};
import full490Meta from '../data/reconstruction/mapillary-route-490.json' with {type:'json'};
import fullLampData from '../data/reconstruction/mapillary-490-south-lamps.json' with {type:'json'};
import north384Meta from '../data/reconstruction/mapillary-route-384.json' with {type:'json'};
import nextSkyMeta from '../data/reconstruction/mapillary-286-skyline-gaussian-browser.json' with {type:'json'};
import northLampData from '../data/reconstruction/mapillary-next-north-lamps.json' with {type:'json'};
import {assetUrl} from './assets.js';
import {createGaussianRadianceLayer} from './gaussianRadianceLayer.js';
import baseForegroundMeta from '../data/reconstruction/mapillary-route-gaussian-browser.json' with {type:'json'};
import extendedForegroundMeta from '../data/reconstruction/mapillary-127-gaussian-browser.json' with {type:'json'};
import nextForegroundMeta from '../data/reconstruction/mapillary-286-gaussian-browser.json' with {type:'json'};
import farForegroundMeta from '../data/reconstruction/mapillary-208-gaussian-browser.json' with {type:'json'};
import baseSkyMeta from '../data/reconstruction/mapillary-skyline-gaussian-browser.json' with {type:'json'};
import extendedSkyMeta from '../data/reconstruction/mapillary-127-skyline-gaussian-browser.json' with {type:'json'};
import farSkyMeta from '../data/reconstruction/mapillary-208-skyline-gaussian-browser.json' with {type:'json'};
import nextLampData from '../data/reconstruction/mapillary-next-south-lamps.json' with {type:'json'};
import westBorderData from '../data/reconstruction/mapillary-208-west-border.json' with {type:'json'};
import lampData from '../data/reconstruction/mapillary-route-lamps.json' with {type:'json'};
import farLampData from '../data/reconstruction/mapillary-far-south-lamps.json' with {type:'json'};
// Stream calibrated source neighborhoods: no 23-view synchronous texture load.
// Every source's cross-supported geometry is in the same local metric frame.
const params=new URLSearchParams(location.search),capture=params.has('capture'),fullRoute=params.has('fullRoute'),nextNorth=params.has('nextNorth')||fullRoute,nextSouth=params.has('nextSouth')||nextNorth,farSouth=params.has('farSouth')||nextSouth,extended=params.has('extended')||farSouth,meta=fullRoute?full490Meta:nextNorth?north384Meta:nextSouth?nextSouthMeta:farSouth?farSouthMeta:extended?southMeta:baseMeta,loader=new THREE.TextureLoader();
const camera=new THREE.PerspectiveCamera(68,innerWidth/innerHeight,.06,2800);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:false});renderer.setPixelRatio(Math.min(devicePixelRatio,1.25));renderer.setSize(innerWidth,innerHeight);renderer.setClearColor(0x10151d,1);document.querySelector('#view').append(renderer.domElement);
const foregroundMeta=nextNorth?mergedNorthForegroundMeta:nextSouth?nextForegroundMeta:farSouth?farForegroundMeta:extended?extendedForegroundMeta:baseForegroundMeta,trainedMeta=nextNorth?north384Meta:nextSouth?nextSouthMeta:farSouth?farSouthMeta:extended?southMeta:baseMeta,trainedSouthZ=trainedMeta.views[0].pose.cameraLocalM[2],trainedNorthZ=trainedMeta.views.at(-1).pose.cameraLocalM[2],skyTrainedSouthZ=nextNorth?nextSouthMeta.views[0].pose.cameraLocalM[2]:trainedSouthZ,skyTrainedNorthZ=nextNorth?nextSouthMeta.views.at(-1).pose.cameraLocalM[2]:trainedNorthZ;
const skyMeta=nextSouth?nextSkyMeta:farSouth?farSkyMeta:extended?extendedSkyMeta:baseSkyMeta;
const skyline=await createGaussianRadianceLayer(renderer,camera,skyMeta.model,skyMeta);const foreground=await createGaussianRadianceLayer(renderer,camera,foregroundMeta.model,foregroundMeta);let skylineEnabled=true,skylineOnly=false,foregroundEnabled=false,foregroundOnly=false;
const anchors=meta.views.map(q=>new THREE.Vector3(...q.pose.cameraLocalM)),[pa,pb,pc]=meta.ground.planeYXZ,[xmin,zmin,xmax,zmax]=meta.ground.boundsXZ;
const gy=(x,z)=>{let y=pa*x+pb*z+pc;const bands=meta.ground.planeBands??(meta.ground.southPlaneYXZ?[{planeYXZ:meta.ground.southPlaneYXZ,blendZ:meta.ground.blendZ}]:[]);for(const band of bands){const [a,b,c]=band.planeYXZ,[l,h]=band.blendZ;y=THREE.MathUtils.lerp(y,a*x+b*z+c,THREE.MathUtils.smoothstep(z,l,h))}return y},span=anchors[0].z-anchors.at(-1).z;
function centerX(z){for(let i=0;i<anchors.length-1;i++){const a=anchors[i],b=anchors[i+1];if(z<=a.z&&z>=b.z)return THREE.MathUtils.lerp(a.x,b.x,(z-a.z)/(b.z-a.z))}return z>anchors[0].z?anchors[0].x:anchors.at(-1).x}
function edge(z){if(nextNorth&&meta.railNorthExtension?.nodes?.length&&z<meta.railNorthExtension.nodes.at(-1).zM){const nodes=meta.railNorthExtension.nodes;let off=nodes[0].offsetM;for(let i=0;i<nodes.length-1;i++){const a=nodes[i],b=nodes[i+1];if(z>=a.zM&&z<=b.zM){off=THREE.MathUtils.lerp(a.offsetM,b.offsetM,(z-a.zM)/(b.zM-a.zM));break}}return centerX(z)+Math.max(3.5,off)}if(farSouth&&z>12&&meta.railExtension?.nodes?.length){const nodes=meta.railExtension.nodes;let offset=nodes.at(-1).offsetM;for(let i=0;i<nodes.length-1;i++){const a=nodes[i],b=nodes[i+1];if(z>=a.zM&&z<=b.zM){offset=THREE.MathUtils.lerp(a.offsetM,b.offsetM,(z-a.zM)/(b.zM-a.zM));break}}return centerX(z)+Math.max(3.5,offset)}const old=11.8+(z+63.9)*.045,n=meta.rail.xAtZMinus64+meta.rail.dxDz*(z+64),w=THREE.MathUtils.smoothstep(-z,58,72);return THREE.MathUtils.lerp(old,n,w)}
const borderNodes=farSouth?westBorderData.nodes:[],borderProfile=westBorderData.profile;
function westBorderAt(z){for(let i=0;i<borderNodes.length-1;i++){const a=borderNodes[i],b=borderNodes[i+1];if(b.zM-a.zM<=4.1&&z>=a.zM&&z<=b.zM)return centerX(z)+THREE.MathUtils.lerp(a.smoothedOffsetM,b.smoothedOffsetM,(z-a.zM)/(b.zM-a.zM))}return null}
function westFloor(z){const b=westBorderAt(z);return b===null?centerX(z)-7.2:Math.min(centerX(z)-7.2,b+.04)}
function clampWalk(x,z){z=THREE.MathUtils.clamp(z,anchors.at(-1).z,anchors[0].z);x=THREE.MathUtils.clamp(x,centerX(z)-2,centerX(z)+2);return new THREE.Vector3(x,gy(x,z)+1.68,z)}
const [atlas,displayAtlas,tile,stone,waterTile]=await Promise.all([loader.loadAsync(assetUrl((meta.groundAssetPrefix??'mapillaryRoute/')+'ground.webp')),loader.loadAsync(assetUrl((meta.groundAssetPrefix??'mapillaryRoute/')+'ground-display.webp')),loader.loadAsync(assetUrl('mapillaryPilot/ground-fallback-tile.webp')),loader.loadAsync(assetUrl('materials/waterfront-granite-color.webp')),loader.loadAsync(assetUrl('mapillaryPilot/water-tile.webp'))]);
for(const t of [atlas,displayAtlas,tile,stone,waterTile])t.colorSpace=THREE.SRGBColorSpace;for(const t of [tile,stone,waterTile]){t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=4}
function ribbon(atlasUV,offset){
 const g=new THREE.BufferGeometry(),P=[],UV=[],ix=[];
 const sections=Math.max(144,Math.ceil((zmax-zmin)/.65));for(let i=0;i<=sections;i++){const z=THREE.MathUtils.lerp(zmin,zmax,i/sections);for(const x of [Math.max(xmin,westFloor(z)),edge(z)+.08]){P.push(x,gy(x,z)+offset,z);UV.push(...(atlasUV?[(x-xmin)/(xmax-xmin),1-(z-zmin)/(zmax-zmin)]:[x/2.5,z/2.5]))}if(i){let j=i*2;ix.push(j-2,j,j-1,j-1,j,j+1)}}
 g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(ix);return g
}
const floor=new THREE.Mesh(ribbon(true,.012),new THREE.MeshBasicMaterial({map:atlas,alphaTest:.65,side:THREE.DoubleSide,toneMapped:false})),displayFloor=new THREE.Mesh(ribbon(true,.012),new THREE.MeshBasicMaterial({map:displayAtlas,side:THREE.DoubleSide,toneMapped:false}));
const rail=new THREE.Group(),dark=new THREE.MeshBasicMaterial({color:0x454646}),granite=new THREE.MeshBasicMaterial({map:stone,color:0xb5b5b5});
const westBorder=new THREE.Group();
function seatingStrip(){
 const P=[],UV=[],I=[];const H=borderProfile.topHeightM,W=borderProfile.widthM;
 for(let i=0;i<borderNodes.length-1;i++){
  const a=borderNodes[i],b=borderNodes[i+1];if(b.zM-a.zM>4.1)continue;
  const n=Math.ceil((b.zM-a.zM)/.5);
  for(let j=0;j<n;j++){
   const z0=THREE.MathUtils.lerp(a.zM,b.zM,j/n),z1=THREE.MathUtils.lerp(a.zM,b.zM,(j+1)/n),x0=westBorderAt(z0),x1=westBorderAt(z1);
   if(x0===null||x1===null)continue;const y0=gy(x0,z0),y1=gy(x1,z1);
   const A=[x0,y0,z0],B=[x1,y1,z1],C=[x0,y0+H,z0],D=[x1,y1+H,z1],E=[x0-W,y0+H,z0],F=[x1-W,y1+H,z1];
   for(const face of [[A,B,C,D],[C,D,E,F]]){const k=P.length/3;P.push(...face.flat());UV.push(z0/.95,0,z1/.95,0,z0/.95,.65,z1/.95,.65);I.push(k,k+1,k+2,k+2,k+1,k+3)}
  }
 }
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);const mat=new THREE.MeshBasicMaterial({map:stone,color:0xaaa9a5,side:THREE.DoubleSide,toneMapped:false});return new THREE.Mesh(g,mat)
}
if(borderNodes.length)westBorder.add(seatingStrip());
const railGeo=new THREE.CylinderGeometry(.025,.025,1,8),postGeo=new THREE.CylinderGeometry(.045,.045,1,8),plinthGeo=new THREE.BoxGeometry(.50,.93,.50),capGeo=new THREE.BoxGeometry(.61,.065,.61);
function beam(A,B,geo,mat){const a=new THREE.Vector3(...A),b=new THREE.Vector3(...B),d=b.clone().sub(a),m=new THREE.Mesh(geo,mat);m.position.copy(a).add(b).multiplyScalar(.5);m.scale.y=d.length();m.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),d.normalize());rail.add(m)}
for(let z=zmin;z<zmax;z+=1.4){const zz=Math.min(zmax,z+1.4),x=edge(z),xx=edge(zz),y=gy(x,z),yy=gy(xx,zz);for(const h of [.36,.54,.72,1.03])beam([x,y+h,z],[xx,yy+h,zz],railGeo,dark);beam([x-.20,y+.12,z],[x,y+1.04,z],postGeo,dark)}
for(let z=nextNorth?zmin:-108;z<zmax;z+=10.4){const x=edge(z),y=gy(x,z);for(const [g,off] of [[plinthGeo,.465],[capGeo,.96]]){const m=new THREE.Mesh(g,granite);m.position.set(x,y+off,z);rail.add(m)}}
// Six triangulated shade centers, not an extrapolated repeating lattice.
const fixtures=(nextNorth?[...lampData.fixtures,...farLampData.fixtures,...nextLampData.fixtures.filter(f=>f.centerWorldM[2]>112),...northLampData.fixtures,...(fullRoute?fullLampData.fixtures:[])]:nextSouth?[...lampData.fixtures,...farLampData.fixtures,...nextLampData.fixtures.filter(f=>f.centerWorldM[2]>112)]:farSouth?[...lampData.fixtures,...farLampData.fixtures]:lampData.fixtures).map(f=>({x:f.centerWorldM[0],z:f.centerWorldM[2],h:f.heightAboveFittedGroundM,w:THREE.MathUtils.clamp(f.diameterEstimateM*.76,.34,.68),shadeHeight:THREE.MathUtils.clamp(f.luminousHeightEstimateM*.80,.44,.76)}));
// The measured luminous outline includes a halo, so use a smaller
// tapered solid shade, with a restrained screen-space optical glow.
const lampFrame=new THREE.MeshBasicMaterial({color:0x514c43});
const haloCanvas=document.createElement('canvas');haloCanvas.width=haloCanvas.height=128;
const hc=haloCanvas.getContext('2d'),hg=hc.createRadialGradient(64,64,4,64,64,64);
hg.addColorStop(0,'rgba(255,219,148,0.28)');hg.addColorStop(.28,'rgba(255,205,109,0.14)');hg.addColorStop(1,'rgba(255,190,80,0)');hc.fillStyle=hg;hc.fillRect(0,0,128,128);
const haloTex=new THREE.CanvasTexture(haloCanvas);haloTex.colorSpace=THREE.SRGBColorSpace;
const shadeMaterial=new THREE.ShaderMaterial({toneMapped:false,vertexShader:'varying vec2 uv0;void main(){uv0=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec2 uv0;void main(){float t=smoothstep(0.,.17,uv0.y)*(1.-smoothstep(.83,1.,uv0.y));vec3 c=mix(vec3(.72,.46,.17),vec3(1.,.91,.66),t);gl_FragColor=vec4(c,1.);}'});
for(const f of fixtures){
 const y=gy(f.x,f.z),h=f.h,H=f.shadeHeight,r=f.w/2;
 beam([f.x,y+.04,f.z],[f.x,y+h-H*.5,f.z],postGeo,dark);
 const profile=[[0,-H*.50],[r*.55,-H*.50],[r*.67,-H*.38],[r*.88,-H*.08],[r,.32*H],[r*.93,.48*H],[0,.50*H]].map(q=>new THREE.Vector2(...q));
 const m=new THREE.Mesh(new THREE.LatheGeometry(profile,24),shadeMaterial);m.position.set(f.x,y+h,f.z);rail.add(m);
 for(const [dy,rr] of [[.49*H,r*.98],[-.49*H,r*.61]]){const q=new THREE.Mesh(new THREE.CylinderGeometry(rr,rr,.024,24),lampFrame);q.position.set(f.x,y+h+dy,f.z);rail.add(q)}
 const halo=new THREE.Sprite(new THREE.SpriteMaterial({map:haloTex,transparent:true,blending:THREE.AdditiveBlending,depthWrite:false,opacity:.75,toneMapped:false}));halo.position.set(f.x,y+h,f.z);halo.scale.setScalar(f.w*2.3);rail.add(halo);
}

// The lower river elevation and physical rail are approximate. The shared
// measured floor is the authoritative walkable height function.
const waterGeo=new THREE.PlaneGeometry(1100,Math.max(340,zmax-zmin+60)),waterX=550;waterGeo.rotateX(-Math.PI/2);waterGeo.translate(waterX,-5.6,(zmin+zmax)/2);
let capturedRiver=true;
function projectedWater(tex,pose,raw){
 const R=pose.rotationCameraToWorld,m=new THREE.Matrix3().set(R[0][0],R[1][0],R[2][0],R[0][1],R[1][1],R[2][1],R[0][2],R[1][2],R[2][2]);
 const mat=new THREE.ShaderMaterial({uniforms:{photo:{value:tex},rawPhoto:{value:raw},rawPhoto1:{value:raw},rawPhoto2:{value:raw},source1:{value:new THREE.Vector3(...pose.cameraLocalM)},source2:{value:new THREE.Vector3(...pose.cameraLocalM)},rot1:{value:m.clone()},rot2:{value:m.clone()},available:{value:new THREE.Vector2()},captured:{value:1},source:{value:new THREE.Vector3(...pose.cameraLocalM)},rot:{value:m},tile:{value:waterTile}},side:THREE.DoubleSide,vertexShader:`varying vec3 p0;void main(){p0=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(p0,1.);}`,fragmentShader:`varying vec3 p0;uniform sampler2D photo,tile,rawPhoto,rawPhoto1,rawPhoto2;uniform float captured;uniform vec2 available;uniform vec3 source,source1,source2;uniform mat3 rot,rot1,rot2;
 vec4 riverSample(sampler2D image,vec3 center,mat3 rotation){
  vec3 w=normalize(p0-center);vec3 r=rotation*w;float u=fract(atan(r.x,-r.z)/6.28318530718+1.),v=.5+asin(clamp(r.y,-1.,1.))/3.14159265;
  vec4 q=texture2D(image,vec2(u,v));float dist=length(p0.xz-center.xz);
  q.a=smoothstep(38.,65.,dist)*(1.-smoothstep(480.,610.,dist))*smoothstep(.20,.45,w.x)*smoothstep(.006,.016,-w.y)*smoothstep(.85,.98,q.a);return q;
 }
 float agreeColor(vec4 a,vec4 b){vec3 diff=abs(a.rgb-b.rgb);return min(a.a,b.a)*(1.-smoothstep(.035,.13,max(max(diff.r,diff.g),diff.b)));}
 void main(){vec3 r=normalize(rot*(p0-source));float u=fract(atan(r.x,-r.z)/6.28318530718+1.),v=.5+asin(clamp(r.y,-1.,1.))/3.14159265;vec3 c=texture2D(photo,vec2(u,v)).rgb;float dist=length(p0.xz-source.xz);vec4 a=riverSample(rawPhoto,source,rot),b=riverSample(rawPhoto1,source1,rot1),e=riverSample(rawPhoto2,source2,rot2);b.a*=available.x;e.a*=available.y;
 // Accept actual water color where at least two independent nearby
 // sources agree. A passing boat or masked person is not static surface.
 float ab=agreeColor(a,b),ae=agreeColor(a,e),be=agreeColor(b,e);
 vec3 sum=(a.rgb+b.rgb)*ab+(a.rgb+e.rgb)*ae+(b.rgb+e.rgb)*be;float den=2.*(ab+ae+be);
 vec3 actual=sum/max(den,1e-5);float safe=max(max(ab,ae),be);
 c=mix(c,actual,captured*smoothstep(.10,.75,safe));
 vec3 rip=texture2D(tile,p0.xz/6.5).rgb;c=mix(rip,c,smoothstep(24.,65.,dist));gl_FragColor=vec4(c,1.);
#include <colorspace_fragment>
}`});
 return new THREE.Mesh(waterGeo,mat)
}
function sphere(C,R,tex){
 const P=[],UV=[],ix=[],w=128,h=64;
 for(let y=0;y<=h;y++)for(let x=0;x<=w;x++){const u=x/w,v=y/h,az=u*Math.PI*2,el=(.5-v)*Math.PI,q=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)],r=R.map(a=>a.reduce((s,n,k)=>s+n*q[k],0));P.push(...r.map((n,j)=>C[j]+1900*n));UV.push(u,1-v)}
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const a=y*(w+1)+x,b=a+1,c=a+w+1,d=c+1;ix.push(a,c,b,b,c,d)}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(ix);
 return new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:tex,side:THREE.DoubleSide,toneMapped:false}));
}
const cache=new Map(),pending=new Map();const limit=6;let loadedTotal=0,evictedTotal=0,maxResident=0,loadError=null;
function evict(i){const v=cache.get(i);if(!v)return;v.geom.dispose();if(v.displayGeom!==v.geom)v.displayGeom.dispose();v.mat.dispose();v.rgb.dispose();v.back.dispose();v.sky.geometry.dispose();v.sky.material.dispose();v.water.material.dispose();cache.delete(i);evictedTotal++}
function rank(){return anchors.map((a,i)=>({i,d:Math.hypot(a.x-camera.position.x,a.z-camera.position.z)})).sort((a,b)=>a.d-b.d)}
function trim(){const protectedIds=new Set(rank().slice(0,3).map(q=>q.i));while(cache.size>limit){let victim=[...cache.keys()].find(i=>!protectedIds.has(i));if(victim===undefined)break;evict(victim)}maxResident=Math.max(maxResident,cache.size)}
async function loadSource(i){
 const q=meta.views[i],prefix=q.assetBase,C=q.pose.cameraLocalM,R=q.pose.rotationCameraToWorld;
 const [rgb,depth,back]=await Promise.all([loader.loadAsync(assetUrl(prefix+'-photo.webp')),loader.loadAsync(assetUrl(prefix+'-depth.webp')),loader.loadAsync(assetUrl(prefix+q.fallbackSuffix))]);rgb.colorSpace=back.colorSpace=THREE.SRGBColorSpace;rgb.anisotropy=4;
 const cv=document.createElement('canvas');cv.width=depth.image.width;cv.height=depth.image.height;const ctx=cv.getContext('2d',{willReadFrequently:true});ctx.drawImage(depth.image,0,0);const pixels=ctx.getImageData(0,0,cv.width,cv.height).data;depth.dispose();
 const W=640,H=320,N=(W+1)*(H+1),P=new Float32Array(N*3),UV=new Float32Array(N*2),D=new Float32Array(N),F=new Uint8Array(N),ix=[],displayIx=[];
 for(let y=0;y<=H;y++)for(let x=0;x<=W;x++){
  const i=y*(W+1)+x,u=x/W,v=y/H,k=(Math.min(cv.height-1,Math.floor(v*cv.height))*cv.width+Math.min(cv.width-1,Math.floor((u%1)*cv.width)))*4,d=.4*Math.pow(1800/.4,(pixels[k]*256+pixels[k+1])/65535);
  const az=2*Math.PI*u,el=(.5-v)*Math.PI,rr=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)];
  for(let j=0;j<3;j++)P[i*3+j]=C[j]+d*(R[j][0]*rr[0]+R[j][1]*rr[1]+R[j][2]*rr[2]);
  D[i]=d;F[i]=pixels[k+2];UV[2*i]=u;UV[2*i+1]=1-v;
 }
 function tri(a,b,c){
  if(F[a]<230||F[b]<230||F[c]<230)return;
  const lo=Math.min(D[a],D[b],D[c]),hi=Math.max(D[a],D[b],D[c]);if(hi-lo>Math.max(.18,.15*lo))return;
  if([a,b,c].every(i=>Math.abs(P[i*3+1]-gy(P[i*3],P[i*3+2]))<.13))return;
  const cx=(P[a*3]+P[b*3]+P[c*3])/3,cy=(P[a*3+1]+P[b*3+1]+P[c*3+1])/3,cz=(P[a*3+2]+P[b*3+2]+P[c*3+2])/3,h=cy-gy(cx,cz);
  // Open Huangpu water has no static architecture between the near rail
  // and the opposite bank. Reject cross-match islands in that volume.
  if(cx>edge(cz)+1.3&&cx<300)return;
  if(h>1.1&&h<5.8&&fixtures.some(f=>Math.hypot(cx-f.x,cz-f.z)<1.5))return;
  if(cx>centerX(cz)-1.5&&cx<edge(cz)+1.3&&h>5.6)return;
  if(Math.abs(cx-centerX(cz))<2.4&&h>.20&&h<2.6)return;
  if(cx>300&&(cy< -6||cy>450))return;
  ix.push(a,b,c)
  // Transient silhouettes missed by semantic masks cause floating
  // fragments across the river edge. In coherent mode the physical rail
  // replaces this uncertain near-field band. Measured-only still shows
  // the original validated triangles and no modeled fixtures.
  if(farSouth&&cx>centerX(cz)+1.8&&cx<edge(cz)+1.35&&h>.12&&h<2.9)return;
  displayIx.push(a,b,c)
 }
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){const a=y*(W+1)+x,b=a+1,c=a+W+1,d=c+1;tri(a,c,b);tri(b,c,d)}
 const geom=new THREE.BufferGeometry();geom.setAttribute('position',new THREE.BufferAttribute(P,3));geom.setAttribute('uv',new THREE.BufferAttribute(UV,2));geom.setIndex(ix);
 const displayGeom=farSouth?new THREE.BufferGeometry():geom;if(farSouth){displayGeom.setAttribute('position',geom.getAttribute('position'));displayGeom.setAttribute('uv',geom.getAttribute('uv'));displayGeom.setIndex(displayIx)}
 const mat=new THREE.MeshBasicMaterial({map:rgb,side:THREE.DoubleSide,alphaTest:.65,toneMapped:false}),mesh=new THREE.Mesh(displayGeom,mat);mesh.frustumCulled=false;
 const scene=new THREE.Scene();scene.add(mesh,displayFloor.clone(),rail.clone(),westBorder.clone());
 const measured=new THREE.Scene();const measuredMesh=new THREE.Mesh(geom,mat);measuredMesh.frustumCulled=false;measured.add(measuredMesh,floor.clone());
 const sky=sphere(C,R,back),water=projectedWater(back,q.pose,rgb),fallback=new THREE.Scene();fallback.add(sky,water);
 return {scene,measured,fallback,geom,displayGeom,mat,rgb,back,sky,water,triangles:ix.length/3,displayTriangles:displayIx.length/3}
}
function ensure(i){if(cache.has(i)){let v=cache.get(i);cache.delete(i);cache.set(i,v);return Promise.resolve(v)}if(pending.has(i))return pending.get(i);
 const p=loadSource(i).then(v=>{cache.set(i,v);pending.delete(i);loadedTotal++;trim();return v}).catch(err=>{pending.delete(i);loadError=String(err);throw err});pending.set(i,p);return p}
async function prepare(){const selected=rank().slice(0,3);await Promise.all(selected.map(q=>ensure(q.i)));trim();return selected}
function requestNear(){for(const q of rank().slice(0,4))if(!cache.has(q.i)&&!pending.has(q.i)&&pending.size<3)ensure(q.i).catch(console.error)}
function target(){const d=renderer.getDrawingBufferSize(new THREE.Vector2()),t=new THREE.WebGLRenderTarget(d.x,d.y,{depthBuffer:true});t.depthTexture=new THREE.DepthTexture(t.width,t.height,THREE.UnsignedIntType);return t}
const slots=[target(),target(),target()],fallback=target(),resolved=target(),screen=new THREE.Scene(),present=new THREE.Scene(),ortho=new THREE.OrthographicCamera(-1,1,1,-1,0,1);
const un={t0:{value:slots[0].texture},t1:{value:slots[1].texture},t2:{value:slots[2].texture},z0:{value:slots[0].depthTexture},z1:{value:slots[1].depthTexture},z2:{value:slots[2].depthTexture},fb:{value:fallback.texture},weights:{value:new THREE.Vector3()},near:{value:camera.near},far:{value:camera.far},mode:{value:0},consensus:{value:true}};
const composite=new THREE.ShaderMaterial({uniforms:un,depthTest:true,depthFunc:THREE.AlwaysDepth,depthWrite:true,vertexShader:`varying vec2 uv0;void main(){uv0=uv;gl_Position=vec4(position,1.);}`,fragmentShader:`
 varying vec2 uv0;uniform sampler2D t0,t1,t2,z0,z1,z2,fb;uniform vec3 weights;uniform float near,far;uniform int mode;uniform bool consensus;
 float meters(float z){return near*far/(far-z*(far-near));}
 void main(){vec3 col[3];col[0]=texture2D(t0,uv0).rgb;col[1]=texture2D(t1,uv0).rgb;col[2]=texture2D(t2,uv0).rgb;
 float ds[3];ds[0]=texture2D(z0,uv0).r;ds[1]=texture2D(z1,uv0).r;ds[2]=texture2D(z2,uv0).r;
 int best=0;float wb=-1.;for(int i=0;i<3;i++){if(ds[i]<.9999999&&weights[i]>0.00001&&weights[i]>wb){best=i;wb=weights[i];}}
 // Prefer a depth supported by another nearby camera when available.
 // A lone foreground outlier must not replace a coherent visible surface.
 if(consensus&&wb>=0.){float sc=-1.;int candidate=best;
  for(int i=0;i<3;i++){if(ds[i]>=.9999999||weights[i]<=.00001)continue;
   float d=meters(ds[i]),support=weights[i];int n=1;
   for(int j=0;j<3;j++){if(j==i||ds[j]>=.9999999||weights[j]<=.00001)continue;
    if(abs(meters(ds[j])-d)<max(.22,.037*d)){support+=weights[j];n++;}}
   if(n>=2&&support>sc){candidate=i;sc=support;}
  }
  if(sc>0.&&!(meters(ds[best])<meters(ds[candidate])*.65&&wb>sc*.65)){best=candidate;wb=weights[best];}
 }
 vec3 outcol=mode==1?vec3(.035,.04,.055):texture2D(fb,uv0).rgb;
 if(wb>=0.){outcol=col[best];float d=meters(ds[best]),den=wb;vec3 sum=outcol*wb;
  for(int i=0;i<3;i++){if(i==best||ds[i]>=.9999999||weights[i]<=.00001)continue;float dd=abs(meters(ds[i])-d);if(dd<max(.22,.037*d)&&length(col[i]-col[best])<.18){sum+=col[i]*weights[i];den+=weights[i];}}outcol=sum/den;}
 gl_FragDepth=wb>=0.?ds[best]:1.;gl_FragColor=vec4(outcol,1.);
 #include <colorspace_fragment>
 }`});screen.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),composite));
const presentMat=new THREE.MeshBasicMaterial({map:resolved.texture,depthTest:false,depthWrite:false,toneMapped:false});present.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),presentMat));
let consensusEnabled=true;
let measuredOnly=false,eyeHeight=true;
function direction(x,y,z){camera.up.set(0,1,0);camera.lookAt(camera.position.clone().add(new THREE.Vector3(x,y,z)))}
function place(x,y,z){camera.position.set(x,y,z)}
function select(i){const p=anchors[i];place(p.x,eyeHeight?gy(p.x,p.z)+1.68:p.y,p.z);direction(-1,-.06,0)}
function render(){
 if(foregroundOnly){renderer.setRenderTarget(null);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);foreground.draw(null,true);renderer.setClearColor(0x10151d,1);document.querySelector('#status').textContent='Learned shared foreground only · '+foreground.count.toLocaleString()+' Gaussians · gray = missing geometry';return;}
 if(skylineOnly){renderer.setRenderTarget(null);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);skyline.draw(null,true);renderer.setClearColor(0x10151d,1);document.querySelector('#status').textContent='Learned Pudong skyline only · '+skyline.count.toLocaleString()+' Gaussians · gray = missing geometry';return;}
 if(!capture)requestNear();const active=rank().filter(q=>cache.has(q.i)).slice(0,3);if(!active.length)return;
 const wt=active.map(q=>1/Math.pow(.65+q.d,2.5));while(wt.length<3)wt.push(0);un.weights.value.set(...wt);un.mode.value=measuredOnly?1:0;
 for(let j=0;j<3;j++){renderer.setRenderTarget(slots[j]);renderer.clear();if(active[j]){let v=cache.get(active[j].i);renderer.render(measuredOnly?v.measured:v.scene,camera)}}
 renderer.setRenderTarget(fallback);renderer.clear();if(!measuredOnly){const v=cache.get(active[0].i),u=v.water.material.uniforms;u.captured.value=capturedRiver?1:0;u.available.value.set(active.length>1?1:0,active.length>2?1:0);for(let j=1;j<=2;j++){const w=cache.get(active[Math.min(j,active.length-1)].i);u['rawPhoto'+j].value=w.rgb;u['source'+j].value.copy(w.water.material.uniforms.source.value);u['rot'+j].value.copy(w.water.material.uniforms.rot.value)}renderer.render(v.fallback,camera);}un.consensus.value=consensusEnabled;renderer.setRenderTarget(resolved);renderer.clear();renderer.render(screen,ortho);renderer.setRenderTarget(null);renderer.render(present,ortho);if(skylineEnabled&&!measuredOnly&&camera.position.z<=skyTrainedSouthZ&&camera.position.z>=skyTrainedNorthZ)skyline.composite(consensusEnabled?resolved.depthTexture:slots[0].depthTexture);if(foregroundEnabled&&!measuredOnly&&camera.position.z<=trainedSouthZ&&camera.position.z>=trainedNorthZ)foreground.composite(resolved.depthTexture,300);
 document.querySelector('#status').textContent=(measuredOnly?'Measured surfaces only':(camera.position.z>trainedSouthZ||camera.position.z<trainedNorthZ)?'New stereo capture (untrained)':foregroundEnabled?'Connected capture + trained foreground':skylineEnabled?'Streamed capture + trained Pudong skyline':'Streamed photographic reconstruction')+' · '+(anchors[0].z-camera.position.z).toFixed(1)+' / '+span.toFixed(1)+' m · '+cache.size+'/'+limit+' source nodes cached'+(loadError?' · source load failed':'');
}
select(fullRoute?Math.floor(anchors.length/2):7);await prepare();
const buttons=Object.fromEntries([...document.querySelectorAll('button')].map(b=>[b.id,b]));Object.values(buttons).forEach(b=>b.hidden=true);
function button(id,label,fn){const b=buttons[id];b.hidden=false;b.textContent=label;b.onclick=async()=>{fn();await prepare();render()}}
button('start','Walk connected capture route',()=>renderer.domElement.requestPointerLock());
button('east','Face Pudong',()=>direction(1,-.04,0));button('west','Face historic Bund',()=>direction(-1,-.04,0));button('north','Northern end',()=>select(anchors.length-1));button('south','Southern end',()=>select(0));button('geo-skyline','Look along north promenade',()=>direction(0,-.06,-1));button('owner-skyline','Look along south promenade',()=>direction(0,-.06,1));
button('skyline-capture','Hide trained Pudong skyline',()=>{foregroundOnly=skylineOnly=false;skylineEnabled=!skylineEnabled;buttons['skyline-capture'].textContent=skylineEnabled?'Hide trained Pudong skyline':'Show trained Pudong skyline'});
button('daylight','Inspect learned skyline only',()=>{foregroundOnly=false;skylineOnly=!skylineOnly;buttons.daylight.textContent=skylineOnly?'Return to connected scene':'Inspect learned skyline only'});
button('weather',nextNorth?'Show trained 384 m foreground':nextSouth?'Show trained 286 m foreground':farSouth?'Show trained 208 m foreground':extended?'Show trained 127 m foreground':'Show trained 81 m foreground',()=>{foregroundOnly=skylineOnly=false;foregroundEnabled=!foregroundEnabled;buttons.weather.textContent=(foregroundEnabled?'Hide trained ':'Show trained ')+(nextNorth?'384 m':nextSouth?'286 m':farSouth?'208 m':extended?'127 m':'81 m')+' foreground'});
button('wet-paving','Inspect learned foreground only',()=>{skylineOnly=false;foregroundOnly=!foregroundOnly;buttons['wet-paving'].textContent=foregroundOnly?'Return to connected scene':'Inspect learned foreground only'});
button('photo','Show measured surfaces only',()=>{foregroundOnly=skylineOnly=false;measuredOnly=!measuredOnly;buttons.photo.textContent=measuredOnly?'Show photographic fallback':'Show measured surfaces only'});
button('plaza','Capture-height inspection',()=>{eyeHeight=!eyeHeight;const p=anchors[rank()[0].i];camera.position.y=eyeHeight?gy(camera.position.x,camera.position.z)+1.68:p.y;buttons.plaza.textContent=eyeHeight?'Capture-height inspection':'Return to eye height'});
button('southern-row',extended?'Return to trained 81 m corridor':'Explore trained 127 m capture',()=>location.search='?mapillaryRoute=1'+(extended?'':'&extended=1')+(capture?'&capture=1':''));
button('owner-layer',fullRoute?'Return to trained 384 m corridor':nextNorth?'Explore full 496 m capture':nextSouth?'Explore extended 384 m capture':farSouth?'Explore trained 286 m capture':'Explore trained 208 m capture',()=>location.search='?mapillaryRoute=1&extended=1&farSouth=1'+(nextSouth||farSouth&&!nextSouth?'&nextSouth=1':'')+(nextSouth&&!nextNorth||nextNorth?'&nextNorth=1':'')+(nextNorth&&!fullRoute?'&fullRoute=1':'')+(capture?'&capture=1':''));
button('mapillary-gaussian360',farSouth?'Return to trained 127 m corridor':'Return to trained 35 m pilot',()=>location.search=(farSouth?'?mapillaryRoute=1&extended=1':'?mapillaryPilot=1&gaussian360=1')+(capture?'&capture=1':''));button('connected-elevation','Return to mapped waterfront',()=>location.search='?realism=1&elevation=connected&plaza=1');
document.querySelector('#studies').hidden=true;document.querySelector('header h1').textContent='The Bund · connected capture';document.querySelector('header p').textContent=span.toFixed(0)+' m · streamed measured stereo + fused ground · appearance fallback';
document.querySelector('#guide p').textContent='WASD / arrows · mouse look · bounded metric corridor · Esc to release';const att=document.querySelector('#attribution');att.textContent='andreymaznyak / Mapillary · CC BY-SA 4.0';att.href='https://www.mapillary.com/app/?pKey=2344813279635492';document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotateOnWorldAxis(new THREE.Vector3(0,1,0),-e.movementX*.002);const q=camera.quaternion.clone();camera.rotateX(-e.movementY*.002);if(Math.abs(camera.getWorldDirection(new THREE.Vector3()).y)>.98)camera.quaternion.copy(q)});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear()});
addEventListener('resize',()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();const d=renderer.getDrawingBufferSize(new THREE.Vector2());[...slots,fallback,resolved].forEach(t=>t.setSize(d.x,d.y));render()});
let last=performance.now();function frame(now){const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;const f=+(keys.has('KeyW')||keys.has('ArrowUp'))-+(keys.has('KeyS')||keys.has('ArrowDown')),s=+(keys.has('KeyD')||keys.has('ArrowRight'))-+(keys.has('KeyA')||keys.has('ArrowLeft'));const d=camera.getWorldDirection(new THREE.Vector3());d.y=0;d.normalize();if(f||s){const q=camera.position.clone().addScaledVector(d,f*dt*1.55).addScaledVector(new THREE.Vector3(-d.z,0,d.x),s*dt*1.55),p=clampWalk(q.x,q.z);if(!eyeHeight)p.y=camera.position.y;camera.position.copy(p)}render();if(!capture)requestAnimationFrame(frame)}
window.__bundRoute={extended,farSouth,nextSouth,nextNorth,fullRoute,capturedRiver:v=>capturedRiver=!!v,edgeX:edge,westBorderAt,westFloor,foregroundIndexed:foreground.indexed,foregroundSortUploadBytes:foreground.sortUploadBytes,foregroundCount:foreground.count,foreground:v=>{foregroundEnabled=!!v;foregroundOnly=false},foregroundOnly:v=>{foregroundOnly=!!v;skylineOnly=false},consensus:v=>{consensusEnabled=!!v},skylineCount:skyline.count,skyline:v=>{skylineEnabled=!!v;skylineOnly=false},skylineOnly:v=>{skylineOnly=!!v},camera,renderer,anchors,span,place,direction,select,clampWalk,groundY:gy,prepare,render,eye:v=>eyeHeight=v,measured:v=>measuredOnly=v,stats:()=>({resident:cache.size,limit,maxResident,loadCount:loadedTotal,evictions:evictedTotal,pending:pending.size,trainIds:meta.views.map(q=>q.id),cachedIds:[...cache.keys()].map(i=>meta.views[i].id),triangles:[...cache.values()].map(v=>v.triangles),displayTriangles:[...cache.values()].map(v=>v.displayTriangles),error:loadError})};
frame(last+1);
