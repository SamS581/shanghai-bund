import * as THREE from 'three';
import meta from '../data/reconstruction/mapillary-2026-rgbd.json' with {type:'json'};
import groundNetwork from '../data/reconstruction/mapillary-ground-network.json' with {type:'json'};
import pavement from '../data/reconstruction/mapillary-pavement.json' with {type:'json'};
import {assetUrl} from './assets.js';
const params=new URLSearchParams(location.search),capture=params.has('capture'),groundStable=params.get('groundStable')==='1';
const camera=new THREE.PerspectiveCamera(68,innerWidth/innerHeight,.06,2600);camera.rotation.order='YXZ';
const renderer=new THREE.WebGLRenderer({antialias:false});renderer.setPixelRatio(Math.min(devicePixelRatio,1.35));renderer.setSize(innerWidth,innerHeight);renderer.autoClear=true;renderer.setClearColor(0x000000,0);document.querySelector('#view').append(renderer.domElement);
const loader=new THREE.TextureLoader(),sources=[],activePoses=meta.views.map(v=>groundStable?groundNetwork.poses.find(p=>p.id===v.id):v.pose),anchors=activePoses.map(v=>new THREE.Vector3(...v.cameraLocalM)),W=512,H=256;
let groundTexture=null,groundGeometry=null,atlasData=null,atlasW=0,atlasH=0,stableGroundVertices=0;
const [pa,pb,pc]=pavement.planeYXZ,[xmin,zmin,xmax,zmax]=pavement.boundsXZ;
const groundY=(x,z)=>pa*x+pb*z+pc;
if(groundStable){
 groundTexture=await loader.loadAsync(assetUrl('mapillary2026/pavement-atlas.webp'));groundTexture.colorSpace=THREE.SRGBColorSpace;groundTexture.anisotropy=8;
 const a=document.createElement('canvas');atlasW=a.width=groundTexture.image.width;atlasH=a.height=groundTexture.image.height;
 const ctx=a.getContext('2d',{willReadFrequently:true});ctx.drawImage(groundTexture.image,0,0);atlasData=ctx.getImageData(0,0,atlasW,atlasH).data;
 groundGeometry=new THREE.BufferGeometry();
 groundGeometry.setAttribute('position',new THREE.Float32BufferAttribute([xmin,groundY(xmin,zmin)+.012,zmin,xmax,groundY(xmax,zmin)+.012,zmin,xmin,groundY(xmin,zmax)+.012,zmax,xmax,groundY(xmax,zmax)+.012,zmax],3));
 groundGeometry.setAttribute('uv',new THREE.Float32BufferAttribute([0,1,1,1,0,0,1,0],2));groundGeometry.setIndex([0,2,1,1,2,3]);
}
function addGround(scene){
 if(!groundGeometry)return;
 const mat=new THREE.MeshBasicMaterial({map:groundTexture,side:THREE.DoubleSide,toneMapped:false,alphaTest:.65});
 const m=new THREE.Mesh(groundGeometry,mat);scene.add(m);
}
function target(){const q=new THREE.WebGLRenderTarget(Math.round(innerWidth*renderer.getPixelRatio()),Math.round(innerHeight*renderer.getPixelRatio()),{depthBuffer:true});q.depthTexture=new THREE.DepthTexture(q.width,q.height,THREE.UnsignedIntType);q.texture.minFilter=THREE.LinearFilter;q.texture.magFilter=THREE.LinearFilter;return q;}
for(let i=0;i<meta.views.length;i++){
 const [rgb,depth]=await Promise.all(['photo','depth'].map(k=>loader.loadAsync(assetUrl('mapillary2026/corridor-'+i+'-'+k+'.webp'))));rgb.colorSpace=THREE.SRGBColorSpace;rgb.anisotropy=4;
 const cv=document.createElement('canvas');cv.width=depth.image.width;cv.height=depth.image.height;const ctx=cv.getContext('2d',{willReadFrequently:true});ctx.drawImage(depth.image,0,0);const pixels=ctx.getImageData(0,0,cv.width,cv.height).data, P=[],UV=[],D=[],strict=[],full=[],C=activePoses[i].cameraLocalM,R=activePoses[i].rotationCameraToWorld,ground=[];
 let photoPixels=null;if(groundStable){const c=document.createElement('canvas');c.width=1024;c.height=512;const ctxt=c.getContext('2d',{willReadFrequently:true});ctxt.drawImage(rgb.image,0,0,1024,512);photoPixels=ctxt.getImageData(0,0,1024,512).data;}
 function meters(x,y){const ix=Math.min(cv.width-1,Math.floor((x%1)*cv.width)),iy=Math.min(cv.height-1,Math.max(0,Math.floor(y*cv.height)));const k=(iy*cv.width+ix)*4;return .4*Math.pow(1800/.4,(pixels[k]*256+pixels[k+1])/65535);}
 for(let y=0;y<=H;y++)for(let x=0;x<=W;x++){
  const u=x/W,v=y/H;let d=meters(u,v);const az=2*Math.PI*u,el=(.5-v)*Math.PI;
  const q=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)];
  const ray=R.map(r=>r.reduce((s,n,k)=>s+n*q[k],0));let g=false;
  if(groundStable&&v>.55&&v<.95){
   const denom=ray[1]-pa*ray[0]-pb*ray[2],dg=(groundY(C[0],C[2])-C[1])/denom;
   if(dg>.4&&dg<16&&d>dg*.51&&d<dg*3.0){
    const px=C[0]+dg*ray[0],pz=C[2]+dg*ray[2],ax=Math.floor((px-xmin)/(xmax-xmin)*atlasW),ay=Math.floor((pz-zmin)/(zmax-zmin)*atlasH);
    if(ax>=0&&ax<atlasW&&ay>=0&&ay<atlasH){const k=(ay*atlasW+ax)*4,ph=(Math.min(511,Math.floor(v*512))*1024+Math.floor(u%1*1024))*4;
     const difference=Math.hypot(atlasData[k]-photoPixels[ph],atlasData[k+1]-photoPixels[ph+1],atlasData[k+2]-photoPixels[ph+2])/441.67;
     const r0=photoPixels[ph],g0=photoPixels[ph+1],b0=photoPixels[ph+2],mx=Math.max(r0,g0,b0),mn=Math.min(r0,g0,b0),mean=(r0+g0+b0)/765;
     const plausible=(mx-mn)/Math.max(mx,1)<.27&&mean>.18&&mean<.89;
     if(atlasData[k+3]>180&&(difference<.16||plausible&&d>dg*.73)){d=dg;g=true;stableGroundVertices++;}
    }
   }
  }
  P.push(...ray.map((n,j)=>C[j]+d*n));UV.push(u,1-v);D.push(d);ground.push(g);
 }
 function tri(a,b,c){full.push(a,b,c);if(groundStable&&ground[a]&&ground[b]&&ground[c])return;const lo=Math.min(D[a],D[b],D[c]),hi=Math.max(D[a],D[b],D[c]);if(hi-lo<Math.max(.13,.12*lo))strict.push(a,b,c)}
 for(let y=0;y<H;y++)for(let x=0;x<W;x++){const a=y*(W+1)+x,b=a+1,c=a+W+1,d=c+1;tri(a,c,b);tri(b,c,d);}
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(strict);
 const complete=g.clone();complete.setIndex(full);
 const spherical=P.slice();for(let k=0;k<D.length;k++){for(let j=0;j<3;j++)spherical[k*3+j]=C[j]+(P[k*3+j]-C[j])*2000/D[k];}
 const sphere=new THREE.BufferGeometry();sphere.setAttribute('position',new THREE.Float32BufferAttribute(spherical,3));sphere.setAttribute('uv',g.attributes.uv);sphere.setIndex(full);
 const mat=new THREE.MeshBasicMaterial({map:rgb,side:THREE.DoubleSide,toneMapped:false});
 const scene=new THREE.Scene(),m=new THREE.Mesh(g,mat);m.frustumCulled=false;scene.add(m);addGround(scene);
 const backup=new THREE.Scene(),b=new THREE.Mesh(complete,mat);b.frustumCulled=false;backup.add(b);addGround(backup);
 const skyBackup=new THREE.Scene(),farMesh=new THREE.Mesh(sphere,mat);farMesh.frustumCulled=false;skyBackup.add(farMesh);sources.push({scene,backup,skyBackup,strict:strict.length/3,complete:full.length/3});
}
// Composite separately rendered depth buffers. Blend only where both views
// agree in linearized depth and color; otherwise prefer the closest capture.
// A complete nearest-view mesh fills residual disocclusions (inferred).
const screen=new THREE.Scene(),ortho=new THREE.OrthographicCamera(-1,1,1,-1,0,1),fallback=target(),slots=[target(),target(),target()];
const uniforms={t0:{value:slots[0].texture},t1:{value:slots[1].texture},t2:{value:slots[2].texture},z0:{value:slots[0].depthTexture},z1:{value:slots[1].depthTexture},z2:{value:slots[2].depthTexture},fb:{value:fallback.texture},weights:{value:new THREE.Vector3(0,1,0)},near:{value:camera.near},far:{value:camera.far},mode:{value:0}};
const mat=new THREE.ShaderMaterial({uniforms,depthTest:false,depthWrite:false,vertexShader:`varying vec2 uv0;void main(){uv0=uv;gl_Position=vec4(position,1.0);}`,fragmentShader:`
 varying vec2 uv0;uniform sampler2D t0,t1,t2,z0,z1,z2,fb;uniform vec3 weights;uniform float near,far;uniform int mode;
 float meters(float z){return near*far/(far-z*(far-near));}
 void main(){
  vec3 col[3];col[0]=texture2D(t0,uv0).rgb;col[1]=texture2D(t1,uv0).rgb;col[2]=texture2D(t2,uv0).rgb;
  float ds[3];ds[0]=texture2D(z0,uv0).r;ds[1]=texture2D(z1,uv0).r;ds[2]=texture2D(z2,uv0).r;
  int best=0;float wbest=-1.;for(int i=0;i<3;i++){if(ds[i]<.9999999&&weights[i]>0.00001&&weights[i]>wbest){best=i;wbest=weights[i];}}
  vec3 outcol=texture2D(fb,uv0).rgb;
  if(wbest>=0.){outcol=col[best];float base=meters(ds[best]),den=wbest;vec3 sum=outcol*wbest;int count=1;
    for(int i=0;i<3;i++){if(i==best||ds[i]>=.9999999||weights[i]<=.00001)continue;float dd=abs(meters(ds[i])-base);float cd=length(col[i]-col[best]);if(dd<max(.32,.045*base)&&cd<.18){sum+=col[i]*weights[i];den+=weights[i];count++;}}
    outcol=sum/den;if(mode==1)outcol=count>1?vec3(.04,.8,.2):vec3(.25,.36,.52);
  }else if(mode==1)outcol=vec3(.9,.19,.07);
  gl_FragColor=vec4(outcol,1.);
  #include <colorspace_fragment>
 }`});
screen.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),mat));
let selected=1,exclude=-1,diagnostic=false,nearestOnly=false,flatFallback=true,originalOnly=false;
const Rmid=activePoses[1].rotationCameraToWorld;
const levelUp=new THREE.Vector3(Rmid[0][1],Rmid[1][1],Rmid[2][1]).normalize();
camera.up.copy(levelUp);
const cameraDirection=(x,y,z)=>{const d=new THREE.Vector3(x,0,z);d.addScaledVector(levelUp,-d.dot(levelUp)).normalize().addScaledVector(levelUp,y);camera.up.copy(levelUp);camera.lookAt(camera.position.clone().add(d));};
function select(i){selected=i;camera.position.copy(anchors[i]);cameraDirection(-1,.13,.65);}
function render(){
 const ds=anchors.map((a,i)=>exclude===i||originalOnly&&i>2?Infinity:a.distanceTo(camera.position));
 const active=ds.map((d,i)=>({d,i})).sort((a,b)=>a.d-b.d).slice(0,3),nearest=active[0].i;const weights=active.map(({d,i})=>!Number.isFinite(d)||nearestOnly&&i!==nearest?0:1/Math.pow(.55+d,3));
 if(ds[nearest]<.025)weights.forEach((_,i)=>weights[i]=+(i===0));
 uniforms.weights.value.set(...weights);uniforms.mode.value=+diagnostic;
 for(let i=0;i<3;i++){renderer.setRenderTarget(slots[i]);renderer.clear();if(weights[i]>0)renderer.render(sources[active[i].i].scene,camera);}
 renderer.setRenderTarget(fallback);renderer.clear();renderer.render(flatFallback?sources[nearest].skyBackup:sources[nearest].backup,camera);
 renderer.setRenderTarget(null);renderer.render(screen,ortho);
 document.querySelector('#status').textContent='2026 photographic corridor · '+(diagnostic?'green: agreeing depth/color, blue: one source, orange: fallback':nearestOnly?'nearest-view RGB-D':'depth-tested multi-view')+' · '+(Math.abs(camera.position.z-anchors[1].z)).toFixed(1)+' m from middle capture · '+(groundStable?'shared observed pavement':'inferred foreground');
}
select(1);
const buttons=Object.fromEntries([...document.querySelectorAll('button')].map(b=>[b.id,b]));Object.values(buttons).forEach(b=>b.hidden=true);
function button(id,label,fn){const b=buttons[id];b.hidden=false;b.textContent=label;b.onclick=()=>{fn();render()};}
button('start','Walk local 2026 capture',()=>renderer.domElement.requestPointerLock());button('east','Pudong',()=>cameraDirection(1,.1,0));button('west','Historic Bund',()=>cameraDirection(-1,.1,.65));button('north','Start of capture',()=>select(0));button('south','End of capture',()=>select(2));button('photo','Nearest source only',()=>{nearestOnly=!nearestOnly;buttons.photo.textContent=nearestOnly?'Depth-tested blend':'Nearest source only'});button('daylight','Show depth support',()=>{diagnostic=!diagnostic;buttons.daylight.textContent=diagnostic?'Show photographic appearance':'Show depth support'});button('connected-elevation',groundStable?'Original RGB-D corridor':'Stabilize actual pavement',()=>location.search=(groundStable?'?mapillaryCorridor=1':'?mapillaryCorridor=1&groundStable=1')+(capture?'&capture=1':''));button('plaza','Use stretched-mesh fallback',()=>{flatFallback=!flatFallback;buttons.plaza.textContent=flatFallback?'Use stretched-mesh fallback':'Use panorama-only gap fallback'});button('weather','Return to mapped waterfront',()=>location.search='?realism=1&elevation=connected&plaza=1');
document.querySelector('header h1').textContent='The Bund · 2026 local photographic corridor';document.querySelector('header p').textContent='Five calibrated 360° photos + measured architecture + estimated foreground depth';
document.querySelector('#guide p').textContent='WASD / arrows · bounded 12 m corridor, 3 m lateral clearance · mouse look · Esc to release';
const att=document.querySelector('#attribution');att.textContent='andreymaznyak / Mapillary (2026), CC BY-SA 4.0';att.href='https://www.mapillary.com/app/?pKey=1619003929977744';
document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
const keys=new Set();addEventListener('keydown',e=>keys.add(e.code));addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;camera.rotateOnWorldAxis(levelUp,-e.movementX*.002);const next=camera.quaternion.clone();camera.rotateX(-e.movementY*.002);const d=camera.getWorldDirection(new THREE.Vector3());if(Math.abs(d.dot(levelUp))>.976)camera.quaternion.copy(next)});
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',!!document.pointerLockElement);keys.clear()});
addEventListener('resize',()=>{renderer.setSize(innerWidth,innerHeight);camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();const q=new THREE.Vector2();renderer.getDrawingBufferSize(q);[...slots,fallback].forEach(t=>t.setSize(q.x,q.y));render()});
let last=performance.now();const a=anchors[0],b=anchors[2];function frame(now){const dt=Math.min(.055,Math.max(0,(now-last)/1000));last=now;const f=+(keys.has('KeyW')||keys.has('ArrowUp'))-+(keys.has('KeyS')||keys.has('ArrowDown')),s=+(keys.has('KeyD')||keys.has('ArrowRight'))-+(keys.has('KeyA')||keys.has('ArrowLeft')),dir=camera.getWorldDirection(new THREE.Vector3()),yaw=Math.atan2(-dir.x,-dir.z),d=1.55*dt/Math.max(1,Math.hypot(f,s));
 camera.position.x=THREE.MathUtils.clamp(camera.position.x+d*(-Math.sin(yaw)*f+Math.cos(yaw)*s),Math.min(a.x,b.x)-1.5,Math.max(a.x,b.x)+1.5);
 camera.position.z=THREE.MathUtils.clamp(camera.position.z+d*(-Math.cos(yaw)*f-Math.sin(yaw)*s),Math.min(a.z,b.z),Math.max(a.z,b.z));
 const t=THREE.MathUtils.clamp((camera.position.z-a.z)/(b.z-a.z),0,1);camera.position.y=groundStable?groundY(camera.position.x,camera.position.z)+THREE.MathUtils.lerp(a.y-groundY(a.x,a.z),b.y-groundY(b.x,b.z),t):THREE.MathUtils.lerp(a.y,b.y,t);render();if(!capture)requestAnimationFrame(frame);
}
window.__bundCorridor={camera,renderer,select,render,anchors,direction:cameraDirection,exclude:i=>{exclude=i;render()},diagnostic:v=>{diagnostic=v;render()},nearest:v=>{nearestOnly=v;render()},originalOnly:v=>{originalOnly=v;render()},fallback:v=>{flatFallback=v;render()},groundStats:{enabled:groundStable,observedAreaM2:groundStable?pavement.observedAreaM2:0,stableGroundVertices},stats:sources.map(v=>({strict:v.strict,complete:v.complete}))};frame(last+1);
