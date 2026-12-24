import * as THREE from 'three';
import {assetUrl} from './assets.js';
// A single geographic parameter cloud serves all heading angles. Layer draws
// in the same framebuffer as the coherent scene and rejects fragments behind
// physically rendered ground/fixture depth. No camera-facing image planes.
export async function createGaussianRadianceLayer(renderer,camera,spec,meta){
 const viewport=renderer.getDrawingBufferSize(new THREE.Vector2());
 const trainingSize=meta.trainingResolution*meta.trainingResolutionScale;
 const unpack=async(m,sp)=>{
  const chunks=await Promise.all(sp.parts.map(async p=>{const r=await fetch(assetUrl((m.assetPrefix??'mapillaryGaussian360/')+p));if(!r.ok)throw Error('Missing Gaussian chunk '+p);return r.arrayBuffer()}));
  const buf=await new Response(new Blob(chunks).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const count=new DataView(buf).getUint32(0,true),data=new Float32Array(buf,4),stride=m.strideFloats??25;
  if(![25,26].includes(stride)||data.length!==count*stride||count!==sp.count)throw Error('Invalid shared Gaussian model');return {count,data,stride};
 };
 let packedModel;
 if(spec.base&&spec.tile){
  // Stream the new independently trained tile, not a second full global field.
  const baseMeta=spec.base,tileMeta=spec.tile;
  const [base,tile,indexResponse]=await Promise.all([unpack(baseMeta,baseMeta.model),unpack(tileMeta,tileMeta.model),fetch(assetUrl(meta.assetPrefix+spec.mergeIndex))]);
  if(!indexResponse.ok)throw Error('Missing merge index');
  const ix=new Uint32Array(await new Response(indexResponse.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  const count=base.count+tile.count-ix.length,stride=26;const data=new Float32Array(count*stride),seen=new Uint8Array(base.count);
  if(count!==spec.count||ix.length>tile.count)throw Error('Invalid tile merge count');
  for(let i=0;i<base.count;i++){data.set(base.data.subarray(i*base.stride,i*base.stride+25),i*stride);data[i*stride+25]=base.stride===26?base.data[i*base.stride+25]:1;}
  const scale=trainingSize/(tileMeta.trainingResolution*tileMeta.trainingResolutionScale);
  for(let i=0;i<tile.count;i++){const dst=i<ix.length?ix[i]:base.count+i-ix.length;if(dst>=count||(i<ix.length&&(dst>=base.count||seen[dst])))throw Error('Invalid duplicated merge index');if(i<ix.length)seen[dst]=1;data.set(tile.data.subarray(i*tile.stride,i*tile.stride+25),dst*stride);data[dst*stride+25]=scale*(tile.stride===26?tile.data[i*tile.stride+25]:1);}
  packedModel={count,data,stride};
 }else packedModel=await unpack(meta,spec);
 const {count,data,stride}=packedModel;
 const scene=new THREE.Scene(),g=new THREE.InstancedBufferGeometry();
 g.setAttribute('position',new THREE.Float32BufferAttribute([-1,-1,0,1,-1,0,1,1,0,-1,1,0],3));g.setIndex([0,1,2,0,2,3]);g.instanceCount=count;
 // Immutable float texture plus one sorted instance index per Gaussian.
 // The expanded model otherwise uploads 25 floats per point every turn.
 const indexed=meta.indexedTexture===true;
 if(stride===26&&!indexed)throw Error('Mixed-resolution Gaussian field requires indexed texture');
 if(stride===26)for(let i=0;i<count;i++)if(!(data[i*stride+25]>0&&data[i*stride+25]<=1))throw Error('Invalid per-Gaussian kernel scale');
 const fields=[['center',3,0],['axis0',3,3],['axis1',3,6],['axis2',3,9],['dc',3,12],['shR',3,15],['shG',3,18],['shB',3,21],['opacity',1,24]];
 const attrs=indexed?[]:fields.map(([name,num,offset])=>{const attr=new THREE.InstancedBufferAttribute(new Float32Array(count*num),num).setUsage(THREE.DynamicDrawUsage);g.setAttribute(name,attr);return {attr,num,offset}});
 let indices=null,packed=null,texWidth=1024;
 if(indexed){
   const height=Math.ceil(count*7/texWidth);
   if(height>renderer.capabilities.maxTextureSize)throw Error('Gaussian field exceeds texture limits');
   const values=new Float32Array(texWidth*height*4);
   for(let i=0;i<count;i++){values.set(data.subarray(i*stride,i*stride+stride),i*28);if(stride===25)values[i*28+25]=1;}
   packed=new THREE.DataTexture(values,texWidth,height,THREE.RGBAFormat,THREE.FloatType);
   packed.minFilter=packed.magFilter=THREE.NearestFilter;packed.generateMipmaps=false;packed.needsUpdate=true;
   indices=new THREE.InstancedBufferAttribute(new Float32Array(count),1).setUsage(THREE.DynamicDrawUsage);g.setAttribute('instanceIndex',indices);
 }
 const u={viewport:{value:viewport},kernelScale:{value:1},kernelRadius:{value:meta.kernel},physicalDepth:{value:null},usePhysicalDepth:{value:false},near:{value:camera.near},far:{value:camera.far},depthMaskMax:{value:meta.depthMaskMax??2800},maxCenterX:{value:1e6},gaussianData:{value:packed},texWidth:{value:texWidth}};
 const material=new THREE.ShaderMaterial({uniforms:u,vertexShader:`
 ${indexed?'attribute float instanceIndex;uniform sampler2D gaussianData;uniform int texWidth;vec4 readData(int i){return texelFetch(gaussianData,ivec2(i%texWidth,i/texWidth),0);}':'attribute vec3 center;attribute vec3 axis0;attribute vec3 axis1;attribute vec3 axis2;attribute vec3 dc;attribute vec3 shR;attribute vec3 shG;attribute vec3 shB;attribute float opacity;'}
 uniform vec2 viewport;uniform float kernelScale;uniform float kernelRadius;uniform float maxCenterX;
 varying vec2 q0;varying vec3 tint;varying float alpha0;varying float centerDepth;
 vec2 projectedAxis(vec3 a,vec3 v,float z,vec2 f){return f*(a.xy/z+v.xy*a.z/(z*z));}
 void main(){
  ${indexed?'int i=int(instanceIndex)*7;vec4 a0=readData(i),a1=readData(i+1),a2=readData(i+2),a3=readData(i+3),a4=readData(i+4),a5=readData(i+5),a6=readData(i+6);vec3 center=a0.xyz,axis0=vec3(a0.w,a1.xy),axis1=vec3(a1.zw,a2.x),axis2=a2.yzw,dc=a3.xyz,shR=vec3(a3.w,a4.xy),shG=vec3(a4.zw,a5.x),shB=a5.yzw;float opacity=a6.x;float relativeKernelScale=a6.y;':'float relativeKernelScale=1.;'}
  vec3 v=(viewMatrix*vec4(center,1.)).xyz;float z=-v.z;centerDepth=z;
  if(z<=.25||center.x>maxCenterX){gl_Position=vec4(2.,2.,2.,1.);q0=vec2(5.);alpha0=0.;tint=vec3(0.);return;}
  vec2 f=vec2(projectionMatrix[0][0]*viewport.x*.5,projectionMatrix[1][1]*viewport.y*.5);
  vec2 a=projectedAxis(mat3(viewMatrix)*axis0,v,z,f);
  vec2 b=projectedAxis(mat3(viewMatrix)*axis1,v,z,f);
  vec2 c=projectedAxis(mat3(viewMatrix)*axis2,v,z,f);
  float xx=a.x*a.x+b.x*b.x+c.x*c.x,xy=a.x*a.y+b.x*b.y+c.x*c.y,yy=a.y*a.y+b.y*b.y+c.y*c.y;
  float eig=.5*(xx+yy+sqrt((xx-yy)*(xx-yy)+4.*xy*xy+1e-8));
  float localKernel=kernelScale*relativeKernelScale;
  float shrink=min(1.,pow(kernelRadius*.62*localKernel,2.)/max(1e-6,eig));
  xx=xx*shrink+.20*localKernel*localKernel;xy*=shrink;yy=yy*shrink+.20*localKernel*localKernel;
  float l0=sqrt(max(xx,1e-8)),l10=xy/l0,l1=sqrt(max(yy-l10*l10,1e-8));
  q0=position.xy*3.16227766;vec2 offset=vec2(l0*q0.x,l10*q0.x+l1*q0.y);
  vec4 clip=projectionMatrix*vec4(v,1.);clip.xy+=offset*2./viewport*clip.w;gl_Position=clip;
  vec3 dir=normalize(cameraPosition-center);vec3 logits=dc+vec3(dot(shR,dir),dot(shG,dir),dot(shB,dir));
  tint=1./(1.+exp(-clamp(logits,vec3(-12.),vec3(12.))));alpha0=opacity;
 }`,fragmentShader:`
 varying vec2 q0;varying vec3 tint;varying float alpha0;varying float centerDepth;
 uniform vec2 viewport;uniform sampler2D physicalDepth;uniform bool usePhysicalDepth;uniform float near,far,depthMaskMax;
 void main(){
  float mahal=dot(q0,q0);if(mahal>10.)discard;float a=min(.985,alpha0*exp(-.5*mahal));if(a<.0008)discard;
  if(usePhysicalDepth){float d=texture2D(physicalDepth,gl_FragCoord.xy/viewport).r;if(d<.9999999){
    float z=near*far/(far-d*(far-near));
    // A small tolerance permits measured radiance on a near-coplanar fixture,
    // but obscured building and vegetation splats do not leak through ground.
    if(z<depthMaskMax&&centerDepth>z+max(.12,.018*z))discard;
  }}
  gl_FragColor=vec4(tint,a);
 }`,transparent:true,depthTest:false,depthWrite:false,side:THREE.DoubleSide,blending:THREE.NormalBlending,toneMapped:false});
 const obj=new THREE.Mesh(g,material);obj.frustumCulled=false;scene.add(obj);
 const order=Array.from({length:count},(_,i)=>i),depth=new Float32Array(count),oldDir=new THREE.Vector3(),d=new THREE.Vector3();
 let ready=false,cullEnabled=indexed&&meta.cpuCull===true,visibleCount=count,dirtyCull=true;
 const oldCamera=new THREE.Vector3(),oldProjection=new THREE.Matrix4(),oldView=new THREE.Matrix4(),oldViewport=new THREE.Vector2(),oldMax={value:Infinity};
 function sort(){
  camera.getWorldDirection(d);if(ready&&oldDir.dot(d)>.99995)return;
  oldDir.copy(d);ready=true;dirtyCull=true;
  // Camera translation changes every projected depth by the same offset,
  // so order needs refreshing only when heading/pitch changes.
  for(let i=0;i<count;i++)depth[i]=data[stride*i]*d.x+data[stride*i+1]*d.y+data[stride*i+2]*d.z;
  order.sort((i,j)=>depth[j]-depth[i]);
  if(indexed&&!cullEnabled){for(let i=0;i<count;i++)indices.array[i]=order[i];indices.needsUpdate=true;}
  for(const {attr,num,offset} of attrs){const dst=attr.array;for(let i=0;i<count;i++){const k=stride*order[i]+offset,ofs=i*num;for(let j=0;j<num;j++)dst[ofs+j]=data[k+j]}attr.needsUpdate=true}
 }
 function resize(){renderer.getDrawingBufferSize(viewport);u.kernelScale.value=viewport.y/trainingSize*Math.tan(THREE.MathUtils.degToRad((meta.trainingFovDeg??88)/2))/Math.tan(THREE.MathUtils.degToRad(camera.fov/2));u.near.value=camera.near;u.far.value=camera.far;}
 // The vertex shader caps the projected covariance eigenvalue. A
 // whole splat fits within this conservative pixel radius, independently
 // of source depth, so off-frustum centers can be rejected exactly.
 function visibility(maxCenterX){
  if(!indexed)return;
  if(!cullEnabled){if(dirtyCull||g.instanceCount!==count){for(let i=0;i<count;i++)indices.array[i]=order[i];indices.clearUpdateRanges();indices.needsUpdate=true;g.instanceCount=count;visibleCount=count;dirtyCull=false;}return;}
  if(!dirtyCull&&oldCamera.equals(camera.position)&&oldProjection.equals(camera.projectionMatrix)&&oldView.equals(camera.matrixWorldInverse)&&oldViewport.equals(viewport)&&oldMax.value===maxCenterX)return;
  const v=camera.matrixWorldInverse.elements,p=camera.projectionMatrix.elements;
  // Three.js perspective camera used by this route has no skew. If
  // film offset/view offsets are applied, include the projection terms.
  const radius=Math.sqrt(10)*Math.sqrt((meta.kernel*.62*u.kernelScale.value)**2+.2*u.kernelScale.value**2)+2;
  const mx=1+2*radius/viewport.x,my=1+2*radius/viewport.y;
  let n=0;
  for(let j=0;j<count;j++){const i=order[j],o=i*stride,x=data[o],y=data[o+1],z=data[o+2];if(x>maxCenterX)continue;
   const vx=v[0]*x+v[4]*y+v[8]*z+v[12],vy=v[1]*x+v[5]*y+v[9]*z+v[13],vz=v[2]*x+v[6]*y+v[10]*z+v[14],w=-vz;
   if(w<=.25||w>camera.far)continue;
   const cx=p[0]*vx+p[8]*vz+p[12],cy=p[5]*vy+p[9]*vz+p[13];
   if(Math.abs(cx)>mx*w||Math.abs(cy)>my*w)continue;indices.array[n++]=i;
  }
  indices.clearUpdateRanges();if(n)indices.addUpdateRange(0,n);indices.needsUpdate=true;g.instanceCount=n;visibleCount=n;
  oldCamera.copy(camera.position);oldProjection.copy(camera.projectionMatrix);oldView.copy(camera.matrixWorldInverse);oldViewport.copy(viewport);oldMax.value=maxCenterX;dirtyCull=false;
 }
 function draw(depthTexture=null,clear=false,maxCenterX=1e6){camera.updateMatrixWorld(true);sort();resize();visibility(maxCenterX);u.maxCenterX.value=maxCenterX;u.physicalDepth.value=depthTexture;u.usePhysicalDepth.value=!!depthTexture;const old=renderer.autoClear;renderer.autoClear=clear;renderer.render(scene,camera);renderer.autoClear=old;}
 const overlay=new THREE.WebGLRenderTarget(viewport.x,viewport.y,{depthBuffer:false});
 const screenScene=new THREE.Scene(),ortho=new THREE.OrthographicCamera(-1,1,1,-1,0,1);
 const screenMat=new THREE.ShaderMaterial({uniforms:{radiance:{value:overlay.texture}},transparent:true,depthTest:false,depthWrite:false,toneMapped:false,vertexShader:'varying vec2 vUv;void main(){vUv=uv;gl_Position=vec4(position,1.);}',fragmentShader:`varying vec2 vUv;uniform sampler2D radiance;void main(){vec4 q=texture2D(radiance,vUv);if(q.a<.02)discard;float strength=q.a*smoothstep(.35,.84,q.a);gl_FragColor=vec4(q.rgb/max(q.a,.001),strength);}`});
 screenScene.add(new THREE.Mesh(new THREE.PlaneGeometry(2,2),screenMat));
 function composite(depthTexture,maxCenterX=1e6){
  resize();if(overlay.width!==viewport.x||overlay.height!==viewport.y)overlay.setSize(viewport.x,viewport.y);
  const target=renderer.getRenderTarget(),color=renderer.getClearColor(new THREE.Color()),alpha=renderer.getClearAlpha(),old=renderer.autoClear;
  renderer.setRenderTarget(overlay);renderer.setClearColor(0x000000,0);renderer.clear();draw(depthTexture,false,maxCenterX);
  renderer.setRenderTarget(target);renderer.setClearColor(color,alpha);renderer.autoClear=false;renderer.render(screenScene,ortho);renderer.autoClear=old;
 }
 resize();return {count,draw,composite,resize,scene,indexed,sortUploadBytes:count*(indexed?4:100),setCull:v=>{cullEnabled=indexed&&!!v;dirtyCull=true},visibleCount:()=>visibleCount};
}
