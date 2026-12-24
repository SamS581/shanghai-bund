import * as THREE from 'three';
import meta from '../data/reconstruction/mapillary-pilot-rgbd.json' with {type:'json'};
import ground from '../data/reconstruction/mapillary-pilot-ground.json' with {type:'json'};
import {assetUrl} from './assets.js';
import {createPilotCoherence} from './pilotCoherence.js';
const params=new URLSearchParams(location.search),capture=params.has('capture'),loader=new THREE.TextureLoader(),withGaussian=params.get('gaussian360')==='1';
const camera=new THREE.PerspectiveCamera(68,innerWidth/innerHeight,.06,2800);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:false});renderer.setPixelRatio(Math.min(devicePixelRatio,1.25));renderer.setSize(innerWidth,innerHeight);renderer.setClearColor(0x000000,0);document.querySelector('#view').append(renderer.domElement);
let gaussianLayer=null,skylineLayer=null,gaussianMode=withGaussian?1:0;
if(withGaussian){const [{createGaussianRadianceLayer},{default:gaussMeta}]=await Promise.all([import('./gaussianRadianceLayer.js'),import('../data/reconstruction/mapillary-gaussian-360-browser.json',{with:{type:'json'}})]);gaussianLayer=await createGaussianRadianceLayer(renderer,camera,gaussMeta.model,gaussMeta);const {default:skyMeta}=await import('../data/reconstruction/mapillary-skyline-gaussian-browser.json',{with:{type:'json'}});skylineLayer=await createGaussianRadianceLayer(renderer,camera,skyMeta.model,skyMeta);}
const anchors=meta.views.map(v=>new THREE.Vector3(...v.pose.cameraLocalM));
const [pa,pb,pc]=ground.planeYXZ,[xmin,zmin,xmax,zmax]=ground.boundsXZ;
const groundY=(x,z)=>pa*x+pb*z+pc;
const coherence=await createPilotCoherence(groundY,renderer.getDrawingBufferSize(new THREE.Vector2()).y);
function centerX(z){
 for(let i=0;i<anchors.length-1;i++){const a=anchors[i],b=anchors[i+1];if(z<=a.z&&z>=b.z)return THREE.MathUtils.lerp(a.x,b.x,(z-a.z)/(b.z-a.z));}
 return z>anchors[0].z?anchors[0].x:anchors.at(-1).x;
}
function clampWalk(x,z){
 z=THREE.MathUtils.clamp(z,anchors.at(-1).z,anchors[0].z);
 return new THREE.Vector3(THREE.MathUtils.clamp(x,centerX(z)-2.0,centerX(z)+2.0),groundY(THREE.MathUtils.clamp(x,centerX(z)-2.0,centerX(z)+2.0),z)+1.68,z);
}
const [atlas,tile,groundFill,regularizedFloor]=await Promise.all([loader.loadAsync(assetUrl('mapillaryPilot/ground.webp')),loader.loadAsync(assetUrl('mapillaryPilot/ground-fallback-tile.webp')),loader.loadAsync(assetUrl('mapillaryPilot/ground-inferred.webp')),loader.loadAsync(assetUrl('mapillaryPilot/ground-regularized.webp'))]);regularizedFloor.colorSpace=THREE.SRGBColorSpace;regularizedFloor.anisotropy=8;groundFill.colorSpace=THREE.SRGBColorSpace;groundFill.anisotropy=8;atlas.colorSpace=THREE.SRGBColorSpace;atlas.anisotropy=8;
tile.colorSpace=THREE.SRGBColorSpace;tile.wrapS=tile.wrapT=THREE.RepeatWrapping;tile.anisotropy=8;
const groundGeo=new THREE.BufferGeometry();groundGeo.setAttribute('position',new THREE.Float32BufferAttribute([xmin,groundY(xmin,zmin)+.012,zmin,xmax,groundY(xmax,zmin)+.012,zmin,xmin,groundY(xmin,zmax)+.012,zmax,xmax,groundY(xmax,zmax)+.012,zmax],3));
groundGeo.setAttribute('uv',new THREE.Float32BufferAttribute([0,1,1,1,0,0,1,0],2));groundGeo.setIndex([0,2,1,1,2,3]);
const tileGeo=new THREE.BufferGeometry(),floorPos=[],floorUV=[],floorIx=[];
for(let i=0;i<=48;i++){const z=THREE.MathUtils.lerp(zmin,zmax,i/48),cx=centerX(z);for(const x of [cx-5.4,cx+5.4]){floorPos.push(x,groundY(x,z)-.015,z);floorUV.push(x/2.5,z/2.5)}if(i>0){const j=i*2;floorIx.push(j-2,j,j-1,j-1,j,j+1)}}
tileGeo.setAttribute('position',new THREE.Float32BufferAttribute(floorPos,3));tileGeo.setAttribute('uv',new THREE.Float32BufferAttribute(floorUV,2));tileGeo.setIndex(floorIx);
const cohGroundGeo=new THREE.BufferGeometry(),cohBaseGeo=new THREE.BufferGeometry(),cp=[],bp0=[],uvc=[],uvb=[],ci=[];
for(let i=0;i<=72;i++){const z=THREE.MathUtils.lerp(zmin,zmax,i/72),left=centerX(z)-7.5,right=coherence.edge(z)+.06;
 for(const x of [left,right]){cp.push(x,groundY(x,z)+.012,z);bp0.push(x,groundY(x,z)-.018,z);uvc.push((x-xmin)/(xmax-xmin),1-(z-zmin)/(zmax-zmin));uvb.push(x/2.5,z/2.5)}
 if(i>0){const j=i*2;ci.push(j-2,j,j-1,j-1,j,j+1)}
}
cohGroundGeo.setAttribute('position',new THREE.Float32BufferAttribute(cp,3));cohGroundGeo.setAttribute('uv',new THREE.Float32BufferAttribute(uvc,2));cohGroundGeo.setIndex(ci);
cohBaseGeo.setAttribute('position',new THREE.Float32BufferAttribute(bp0,3));cohBaseGeo.setAttribute('uv',new THREE.Float32BufferAttribute(uvb,2));cohBaseGeo.setIndex(ci);
const groundMat=new THREE.MeshBasicMaterial({map:atlas,side:THREE.DoubleSide,toneMapped:false,alphaTest:.68});
const tileMat=new THREE.MeshBasicMaterial({map:tile,side:THREE.DoubleSide,toneMapped:false});
const regularizedMat=new THREE.MeshBasicMaterial({map:regularizedFloor,side:THREE.DoubleSide,toneMapped:false,alphaTest:.68});
const fillMat=new THREE.MeshBasicMaterial({map:groundFill,side:THREE.DoubleSide,toneMapped:false,alphaTest:.68});
function maskMat(tex,color){return new THREE.ShaderMaterial({side:THREE.DoubleSide,uniforms:{atlas:{value:tex},tint:{value:new THREE.Color(color)}},vertexShader:'varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec2 vUv; uniform sampler2D atlas; uniform vec3 tint; void main(){if(texture2D(atlas,vUv).a<.68)discard;gl_FragColor=vec4(tint,1.);\n#include <colorspace_fragment>\n}'})}
const diagGround=maskMat(atlas,0x25cfb0),diagFill=maskMat(groundFill,0x425eba),diagRegularized=maskMat(regularizedFloor,0x425eba);
const measuredMat=new THREE.MeshBasicMaterial({color:0x25fa69,side:THREE.DoubleSide,toneMapped:false});
const inferredMat=new THREE.MeshBasicMaterial({color:0x425eba,side:THREE.DoubleSide,toneMapped:false});
const fallbackMat=new THREE.MeshBasicMaterial({color:0xda5c23,side:THREE.DoubleSide,toneMapped:false});
function addGround(scene,diagnostic=false,base=false,only=false,coh=false){
 if(base)scene.add(new THREE.Mesh(coh?cohBaseGeo:tileGeo,diagnostic?fallbackMat:tileMat));
 if(coh&&!only){scene.add(new THREE.Mesh(cohGroundGeo,diagnostic?diagRegularized:regularizedMat));return;}
 // Ground diagnostic preserves atlas alpha instead of coloring unsupported areas.
 if(!only){const fill=new THREE.Mesh(coh?cohGroundGeo:groundGeo,diagnostic?diagFill:fillMat);fill.position.y=-.009;scene.add(fill)}
 scene.add(new THREE.Mesh(coh?cohGroundGeo:groundGeo,diagnostic?diagGround:groundMat));
}
const sources=[],W=640,H=320;
function makeSphere(C,R,texture){
 const pp=[],uv=[],ix=[],w=128,h=64;
 for(let y=0;y<=h;y++)for(let x=0;x<=w;x++){
  const u=x/w,v=y/h,az=u*Math.PI*2,el=(.5-v)*Math.PI,q=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)];
  const r=R.map(a=>a.reduce((s,n,k)=>s+n*q[k],0));pp.push(...r.map((n,j)=>C[j]+1900*n));uv.push(u,1-v);
 }
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){const a=y*(w+1)+x,b=a+1,c=a+w+1,d=c+1;ix.push(a,c,b,b,c,d)}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pp,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(ix);return new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:texture,side:THREE.DoubleSide,toneMapped:false}));
}
for(let i=0;i<meta.views.length;i++){
 const [rgb,depth,back,clean]=await Promise.all(['photo','depth','fallback','coherent'].map(k=>loader.loadAsync(assetUrl('mapillaryPilot/view-'+i+'-'+k+'.webp'))));
 rgb.colorSpace=THREE.SRGBColorSpace;back.colorSpace=THREE.SRGBColorSpace;clean.colorSpace=THREE.SRGBColorSpace;rgb.anisotropy=4;
 const cv=document.createElement('canvas');cv.width=depth.image.width;cv.height=depth.image.height;const ctxt=cv.getContext('2d',{willReadFrequently:true});ctxt.drawImage(depth.image,0,0);
 const pixels=ctxt.getImageData(0,0,cv.width,cv.height).data,P=[],UV=[],D=[],F=[],observed=[],inferred=[],farObserved=[],C=meta.views[i].pose.cameraLocalM,R=meta.views[i].pose.rotationCameraToWorld;
 for(let y=0;y<=H;y++)for(let x=0;x<=W;x++){
  const u=x/W,v=y/H,ix=Math.min(cv.width-1,Math.floor((u%1)*cv.width)),iy=Math.min(cv.height-1,Math.floor(v*cv.height));const k=(iy*cv.width+ix)*4;
  const d=.4*Math.pow(1800/.4,(pixels[k]*256+pixels[k+1])/65535),f=pixels[k+2];
  const az=2*Math.PI*u,el=(.5-v)*Math.PI,q=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)];const ray=R.map(a=>a.reduce((sum,n,k)=>sum+n*q[k],0));
  P.push(...ray.map((n,j)=>C[j]+d*n));UV.push(u,1-v);D.push(d);F.push(f);
 }
 function tri(a,b,c){
  const flags=[F[a],F[b],F[c]];if(flags.some(f=>f<40)||flags.every(f=>f>60&&f<125))return;
  const lo=Math.min(D[a],D[b],D[c]),hi=Math.max(D[a],D[b],D[c]);if(hi-lo>Math.max(.18,.22*lo))return;
  const obs=flags.every(f=>f>230);(obs?observed:inferred).push(a,b,c);if(obs&&[a,b,c].every(k=>P[k*3]<-.8&&P[k*3+1]>groundY(P[k*3],P[k*3+2])+.35)&&lo>3&&hi-lo<Math.max(.10,.14*lo))farObserved.push(a,b,c)
 }
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){const a=y*(W+1)+x,b=a+1,c=a+W+1,d=c+1;tri(a,c,b);tri(b,c,d)}
 const pAttr=new THREE.Float32BufferAttribute(P,3),uvAttr=new THREE.Float32BufferAttribute(UV,2);
 function geo(index){const g=new THREE.BufferGeometry();g.setAttribute('position',pAttr);g.setAttribute('uv',uvAttr);g.setIndex(index);return g}
 const og=geo(observed),ig=geo(inferred),fg=geo(farObserved),photoMat=new THREE.MeshBasicMaterial({map:rgb,side:THREE.DoubleSide,toneMapped:false,alphaTest:.65});
 function srcScene(diag=false,only=false){const s=new THREE.Scene();const o=new THREE.Mesh(og,diag?measuredMat:photoMat);o.frustumCulled=false;s.add(o);if(!only){const v=new THREE.Mesh(ig,diag?inferredMat:photoMat);v.frustumCulled=false;s.add(v)}addGround(s,diag,false,only);return s}
 const fallbackScene=new THREE.Scene();fallbackScene.add(makeSphere(C,R,back));addGround(fallbackScene,false,true);
 const rawFallback=new THREE.Scene();rawFallback.add(makeSphere(C,R,rgb));
 function coherentScene(diag=false,only=false){const s=new THREE.Scene(),d=new THREE.Mesh(fg,diag?measuredMat:photoMat);d.frustumCulled=false;s.add(d);coherence.add(s,clean,meta.views[i].pose,diag,only);addGround(s,diag,!only,only,true);return s}
 const cleanFallback=new THREE.Scene();cleanFallback.add(makeSphere(C,R,clean));
 const physical=withGaussian?new THREE.Scene():null;
 if(physical){coherence.add(physical,clean,meta.views[i].pose,false,false,false);addGround(physical,false,true,false,true)}
 sources.push({physical,coherent:coherentScene(),coherentMeasured:coherentScene(false,true),coherentDiag:coherentScene(true),coherentMeasuredDiag:coherentScene(true,true),cleanFallback,farObserved:farObserved.length/3,scene:srcScene(),measured:srcScene(false,true),diag:srcScene(true),measuredDiag:srcScene(true,true),fallbackScene,rawFallback,observed:observed.length/3,inferred:inferred.length/3});
}
function target(){const d=renderer.getDrawingBufferSize(new THREE.Vector2()),q=new THREE.WebGLRenderTarget(d.x,d.y,{depthBuffer:true});q.depthTexture=new THREE.DepthTexture(q.width,q.height,THREE.UnsignedIntType);q.texture.minFilter=THREE.LinearFilter;q.texture.magFilter=THREE.LinearFilter;return q;}
const slots=[target(),target(),target()],fallback=target(),physicalDepth=withGaussian?target():null,screen=new THREE.Scene(),ortho=new THREE.OrthographicCamera(-1,1,1,-1,0,1);
const un={t0:{value:slots[0].texture},t1:{value:slots[1].texture},t2:{value:slots[2].texture},z0:{value:slots[0].depthTexture},z1:{value:slots[1].depthTexture},z2:{value:slots[2].depthTexture},fb:{value:fallback.texture},weights:{value:new THREE.Vector3()},near:{value:camera.near},far:{value:camera.far},mode:{value:0}};
const mat=new THREE.ShaderMaterial({uniforms:un,depthTest:false,depthWrite:false,vertexShader:`varying vec2 uv0;void main(){uv0=uv;gl_Position=vec4(position,1.0);}`,fragmentShader:`
 varying vec2 uv0;uniform sampler2D t0,t1,t2,z0,z1,z2,fb;uniform vec3 weights;uniform float near,far;uniform int mode;
 float meters(float z){return near*far/(far-z*(far-near));}
 void main(){
  vec3 col[3];col[0]=texture2D(t0,uv0).rgb;col[1]=texture2D(t1,uv0).rgb;col[2]=texture2D(t2,uv0).rgb;
  float ds[3];ds[0]=texture2D(z0,uv0).r;ds[1]=texture2D(z1,uv0).r;ds[2]=texture2D(z2,uv0).r;
  int best=0;float wb=-1.;for(int i=0;i<3;i++){if(ds[i]<.9999999&&weights[i]>0.00001&&weights[i]>wb){best=i;wb=weights[i];}}
  vec3 outcol=mode==1?vec3(.66,.18,.035):texture2D(fb,uv0).rgb;
  if(mode==2)outcol=vec3(.02,.025,.04);
  if(wb>=0.){outcol=col[best];float base=meters(ds[best]);vec3 sum=outcol*wb;float den=wb;
   if(mode==0)for(int i=0;i<3;i++){if(i==best||ds[i]>=.9999999||weights[i]<=.00001)continue;float dd=abs(meters(ds[i])-base),cd=length(col[i]-col[best]);if(dd<max(.26,.045*base)&&cd<.19){sum+=col[i]*weights[i];den+=weights[i];}}
   outcol=sum/den;
  }
  gl_FragColor=vec4(outcol,1.);
  #include <colorspace_fragment>
 }`});
screen.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),mat));
let measuredOnly=false,diagnostic=false,nearestOnly=false,panoramaOnly=false,eyeHeight=true,coherent=params.get('coherent')!=='0';
function direction(x,y,z){camera.up.set(0,1,0);camera.lookAt(camera.position.clone().add(new THREE.Vector3(x,y,z)))}
function place(x,y,z){camera.position.set(x,y,z)}
function select(i){const q=anchors[i];place(q.x,eyeHeight?groundY(q.x,q.z)+1.68:q.y,q.z);direction(-1,-.1,.15)}
function render(){
 if(gaussianLayer&&gaussianMode===2){
  renderer.setRenderTarget(null);renderer.setClearColor(new THREE.Color().setRGB(.43,.43,.43,THREE.SRGBColorSpace),1);
  if(skylineLayer){skylineLayer.draw(null,true);gaussianLayer.draw(null,false)}else gaussianLayer.draw(null,true);renderer.setClearColor(0x000000,0);
  document.querySelector('#status').textContent='Learned 3D only · '+(gaussianLayer.count+(skylineLayer?.count??0)).toLocaleString()+' Gaussians · gray = missing capture';
  return;
 }
 const active=anchors.map((p,i)=>({d:p.distanceTo(camera.position),i})).sort((a,b)=>a.d-b.d).slice(0,3),nearest=active[0].i;
 const weights=active.map(({d,i})=>nearestOnly&&i!==nearest?0:1/Math.pow(.5+d,2.5));un.weights.value.set(...weights);un.mode.value=diagnostic?1:measuredOnly?2:0;
 if(panoramaOnly){renderer.setRenderTarget(null);renderer.render(sources[nearest].fallbackScene,camera);return}
 for(let j=0;j<3;j++){renderer.setRenderTarget(slots[j]);renderer.clear();if(weights[j]>0){const s=sources[active[j].i];renderer.render(coherent?(diagnostic?(measuredOnly?s.coherentMeasuredDiag:s.coherentDiag):(measuredOnly?s.coherentMeasured:s.coherent)):(diagnostic?(measuredOnly?s.measuredDiag:s.diag):(measuredOnly?s.measured:s.scene)),camera)}}
 renderer.setRenderTarget(fallback);renderer.clear();if(!measuredOnly&&!diagnostic)renderer.render(coherent?sources[nearest].cleanFallback:sources[nearest].fallbackScene,camera);
 renderer.setRenderTarget(null);renderer.render(screen,ortho);
 if(gaussianLayer&&gaussianMode===1){renderer.setRenderTarget(physicalDepth);renderer.clear();renderer.render(sources[nearest].physical,camera);renderer.setRenderTarget(null);if(skylineLayer)skylineLayer.composite(physicalDepth.depthTexture);gaussianLayer.composite(physicalDepth.depthTexture);document.querySelector('#status').textContent='360° trained hybrid · '+(gaussianLayer.count+(skylineLayer?.count??0)).toLocaleString()+' Gaussians · '+(anchors[0].z-camera.position.z).toFixed(1)+' m · '+(eyeHeight?'eye-height':'capture-height');return;}
 document.querySelector('#status').textContent=(diagnostic?'Support: green measured, blue inferred, orange fallback':measuredOnly?'Observed stereo + shared ground only':nearestOnly?'Single nearest RGB-D view':coherent?'Coherent static reconstruction':'Raw RGB-D experiment')+' · '+(anchors[0].z-camera.position.z).toFixed(1)+' m / '+(anchors[0].z-anchors.at(-1).z).toFixed(1)+' m · '+(eyeHeight?'1.68 m walk-height':'capture-height inspection');
}
select(4);
const buttons=Object.fromEntries([...document.querySelectorAll('button')].map(b=>[b.id,b]));Object.values(buttons).forEach(b=>b.hidden=true);
function button(id,label,fn){const b=buttons[id];b.hidden=false;b.textContent=label;b.onclick=()=>{fn();render()}}
button('start','Walk reconstructed 35 m pilot',()=>renderer.domElement.requestPointerLock());button('east','Pudong',()=>direction(1,.04,0));button('west','Historic Bund',()=>direction(-1,.04,0));button('north','North capture',()=>select(anchors.length-1));button('south','South capture',()=>select(0));
button('photo','Measured only',()=>{measuredOnly=!measuredOnly;buttons.photo.textContent=measuredOnly?'Hybrid photograph mode':'Measured only'});
button('daylight','Show support',()=>{diagnostic=!diagnostic;buttons.daylight.textContent=diagnostic?'Show appearance':'Show support'});
button('plaza','Capture-height inspection',()=>{eyeHeight=!eyeHeight;let i=anchors.map(p=>Math.abs(p.z-camera.position.z)).indexOf(Math.min(...anchors.map(p=>Math.abs(p.z-camera.position.z))));camera.position.y=eyeHeight?groundY(camera.position.x,camera.position.z)+1.68:anchors[i].y;buttons.plaza.textContent=eyeHeight?'Capture-height inspection':'Return to eye height'});
button('wet-paving',coherent?'Raw RGB-D experiment':'Coherent reconstruction',()=>{coherent=!coherent;buttons['wet-paving'].textContent=coherent?'Raw RGB-D experiment':'Coherent reconstruction'});
if(withGaussian){
 buttons.daylight.hidden=true;
 button('photo','Show learned geometry only',()=>{gaussianMode=gaussianMode===2?1:2;buttons.photo.textContent=gaussianMode===2?'Show integrated hybrid':'Show learned geometry only';buttons['wet-paving'].textContent='Compare previous coherent pilot'});
 button('wet-paving','Compare previous coherent pilot',()=>{gaussianMode=gaussianMode===0?1:0;buttons['wet-paving'].textContent=gaussianMode===0?'Return to trained hybrid':'Compare previous coherent pilot';buttons.photo.textContent='Show learned geometry only'});
 button('geo-skyline','Face north along waterfront',()=>direction(0,-.06,-1));
 button('owner-skyline','Face south along waterfront',()=>direction(0,-.06,1));
}
button('connected-elevation','Return to mapped waterfront',()=>location.search='?realism=1&elevation=connected&plaza=1');
document.querySelector('#studies').hidden=true;document.querySelector('header h1').textContent=withGaussian?'The Bund · 360° trained pilot':'The Bund · 2026 dense pilot';document.querySelector('header p').textContent=withGaussian?'Shared learned 3D + physical ground / fixtures + photo fallback · 35 m':'35 m, ten training views · measured depth + inferred static completion';
document.querySelector('#guide p').textContent='WASD / arrows · mouse look · lateral movement bounded to the local pilot · Esc to release';
const att=document.querySelector('#attribution');att.textContent='andreymaznyak / Mapillary · CC BY-SA 4.0';att.href='https://www.mapillary.com/app/?pKey=1465867939032468';document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotateOnWorldAxis(new THREE.Vector3(0,1,0),-e.movementX*.002);const old=camera.quaternion.clone();camera.rotateX(-e.movementY*.002);if(Math.abs(camera.getWorldDirection(new THREE.Vector3()).y)>.98)camera.quaternion.copy(old)});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear()});
addEventListener('resize',()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();const d=renderer.getDrawingBufferSize(new THREE.Vector2());coherence.pointScale.value=d.y/Math.tan(THREE.MathUtils.degToRad(68/2));[...slots,fallback,...(physicalDepth?[physicalDepth]:[])].forEach(t=>t.setSize(d.x,d.y));render()});
let last=performance.now();function frame(now){const dt=Math.min(.05,Math.max(0,(now-last)/1000));last=now;const f=+(keys.has('KeyW')||keys.has('ArrowUp'))-+(keys.has('KeyS')||keys.has('ArrowDown')),s=+(keys.has('KeyD')||keys.has('ArrowRight'))-+(keys.has('KeyA')||keys.has('ArrowLeft'));const d=camera.getWorldDirection(new THREE.Vector3());d.y=0;d.normalize();const r=new THREE.Vector3(-d.z,0,d.x);if(f||s){const next=camera.position.clone().addScaledVector(d,f*dt*1.55).addScaledVector(r,s*dt*1.55);const q=clampWalk(next.x,next.z);if(!eyeHeight)q.y=camera.position.y;camera.position.copy(q)}render();if(!capture)requestAnimationFrame(frame)}
window.__bundPilot={skylineCount:skylineLayer?.count??0,gaussianCount:gaussianLayer?.count??0,gaussian:v=>{gaussianMode=Number(v);},gaussianMode:()=>gaussianMode,camera,renderer,anchors,place,direction,select,render,clampWalk,groundY,measured:v=>{measuredOnly=v},diagnostic:v=>{diagnostic=v},nearest:v=>{nearestOnly=v},panorama:v=>{panoramaOnly=v},eye:v=>{eyeHeight=v},coherent:v=>{coherent=v},coherenceStats:{surfels:coherence.surfels,fixtures:coherence.fixtures},stats:sources.map(s=>({observedTriangles:s.observed,inferredTriangles:s.inferred,farObservedTriangles:s.farObserved})),groundStats:ground,trainIds:meta.views.map(v=>v.id)};
frame(last+1);
