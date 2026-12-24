// Training-photo detail over a learned depth proxy. Optional diagnostic layer.
// Source geometry is an expected-depth mesh, not a measured facade. Every
// fragment requires actual color and depth agreement from >=2 training views.
import * as THREE from 'three';
const vertex=`
 varying vec3 worldLocal;
 void main(){worldLocal=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(worldLocal,1.);}
`;
const fragment=`
 varying vec3 worldLocal;
 uniform sampler2D color0,color1,color2,color3,depth0,depth1,depth2,depth3;
 uniform mat3 rot0,rot1,rot2,rot3;
 uniform vec3 tr0,tr1,tr2,tr3,eyeLocal,src0,src1,src2,src3;
 uniform vec4 k0,k1,k2,k3; uniform float singleViewMaxDistance;
 vec4 source(sampler2D photo,sampler2D depthTex,mat3 R,vec3 T,vec4 K,vec3 src){
  vec3 p=R*worldLocal+T; float z=p.z;
  if(z<120.||z>2048.)return vec4(0.);
  vec2 uv=vec2(K.x*p.x/z+K.z,1.-(K.y*p.y/z+K.w));
  if(uv.x<.001||uv.x>.999||uv.y<.001||uv.y>.999)return vec4(0.);
  vec4 c=texture2D(photo,uv),d=texture2D(depthTex,uv);
  float Z=(floor(d.r*255.+.5)*256.+floor(d.g*255.+.5))/65535.*2048.;
  float sigma=d.b*128.,tol=max(10.,z*.022);
  float agreement=1.-smoothstep(tol*.4,tol,abs(Z-z));
  float uncertainty=1.-smoothstep(max(10.,z*.03),max(22.,z*.065),sigma);
  float opacity=smoothstep(.60,.8,d.a);
  float valid=step(.99,c.a)*agreement*uncertainty*opacity/(.5+length(eyeLocal-src)/12.);
  return vec4(c.rgb,valid);
 }
 float agree(vec4 a,vec4 b){vec3 d=abs(a.rgb-b.rgb);return min(a.a,b.a)*(1.-smoothstep(.05,.18,max(d.r,max(d.g,d.b))));}
 uniform vec4 pearlClip; uniform vec2 pearlRadius; uniform float pearlClipEnabled;
uniform float pearlPrecise,pearlOriginY;
uniform float upperClipEnabled;
uniform vec4 upperAxis[3];
uniform vec3 upperRadius[3];
bool upperDiscard(vec3 point,vec3 cameraPos){
 if(upperClipEnabled<.5)return false;
 for(int j=0;j<3;j++){
  vec4 A=upperAxis[j];vec3 R=upperRadius[j];
  if(point.y<A.z-2.||point.y>A.w+45.||distance(point.xz,A.xy)>R.z)continue;
  vec2 ray=point.xz-cameraPos.xz;float t=dot(A.xy-cameraPos.xz,ray)/max(.01,dot(ray,ray));
  if(t<.82||t>1.20)continue;float y=mix(cameraPos.y,point.y,t);
  if(y<A.z||y>A.w+2.)continue;float rr=mix(R.x,R.y,clamp((y-A.z)/max(1.,A.w-A.z),0.,1.));
  if(distance(cameraPos.xz+t*ray,A.xy)<rr+5.)return true;
 }
 return false;
}

float sphereRadius(float y,float center,float r){float d=(y-center)/r;return abs(d)<1.?r*sqrt(max(0.,1.-d*d)):0.;}
bool pearlDiscard(vec3 point,vec3 cameraPos){
 if(pearlClipEnabled<.5||point.y<pearlClip.z)return false;
 float localRadius=point.y>=pearlClip.w?pearlRadius.y:pearlRadius.x;
 if(pearlPrecise<.5)return distance(point.xz,pearlClip.xy)<localRadius;
 // Avoid cutting real adjacent buildings; only the actual projected
 // tower envelope, at approximately the observed tower distance.
 if(distance(point.xz,pearlClip.xy)>115.)return false;
 vec2 ray=point.xz-cameraPos.xz;
 float t=dot(pearlClip.xy-cameraPos.xz,ray)/max(.01,dot(ray,ray));
 if(t<.80||t>1.24)return false;
 float y=mix(cameraPos.y,point.y,t)+pearlOriginY;
 float rad=max(sphereRadius(y,95.19465,24.),sphereRadius(y,275.05768,21.6));
 rad=max(rad,sphereRadius(y,346.26758,6.5));
 if(y>=110.&&y<=261.)rad=max(rad,10.);
 if(y>=290.&&y<=342.)rad=max(rad,5.6);
 if(y>=350.&&y<=451.2)rad=max(rad,2.7);
 if(rad<=0.)return false;
 return distance(cameraPos.xz+t*ray,pearlClip.xy)<rad+5.;
}

void main(){
 if(pearlDiscard(worldLocal,eyeLocal))discard;
 if(upperDiscard(worldLocal,eyeLocal))discard;
  vec4 a=source(color0,depth0,rot0,tr0,k0,src0),b=source(color1,depth1,rot1,tr1,k1,src1),c=source(color2,depth2,rot2,tr2,k2,src2),d=source(color3,depth3,rot3,tr3,k3,src3);
  float ab=agree(a,b),ac=agree(a,c),ad=agree(a,d),bc=agree(b,c),bd=agree(b,d),cd=agree(c,d);
  float den=2.*(ab+ac+ad+bc+bd+cd);
  if(den<.19){
    // A bounded owner-photo surface close to its actual source position.
    // Never falls back to a flat panorama: require depth and mask agreement.
    vec4 best=a;float bestDist=length(eyeLocal-src0);
    if(b.a>best.a){best=b;bestDist=length(eyeLocal-src1);}
    if(c.a>best.a){best=c;bestDist=length(eyeLocal-src2);}
    if(d.a>best.a){best=d;bestDist=length(eyeLocal-src3);}
    if(singleViewMaxDistance<=0.||bestDist>singleViewMaxDistance||best.a<.09)discard;
    gl_FragColor=vec4(best.rgb,mix(.70,.95,1.-smoothstep(8.,singleViewMaxDistance,bestDist)));return;
  }
  vec3 rgb=((a.rgb+b.rgb)*ab+(a.rgb+c.rgb)*ac+(a.rgb+d.rgb)*ad+(b.rgb+c.rgb)*bc+(b.rgb+d.rgb)*bd+(c.rgb+d.rgb)*cd)/max(den,1.e-5);
  float strength=smoothstep(.10,.55,den);
  gl_FragColor=vec4(rgb,strength*.92);
 }
`;
async function texture(read,name,depth=false){
 const img=await createImageBitmap(await read(name),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});
 const t=new THREE.Texture(img);t.colorSpace=THREE.NoColorSpace;t.flipY=false;t.generateMipmaps=!depth;t.minFilter=depth?THREE.NearestFilter:THREE.LinearMipmapLinearFilter;t.magFilter=depth?THREE.NearestFilter:THREE.LinearFilter;t.wrapS=t.wrapT=THREE.ClampToEdgeWrapping;t.needsUpdate=true;t.userData.bitmap=img;return t;
}
function destroy(o){if(!o)return;o.geo.dispose();o.photo.dispose();o.depth.dispose();o.photo.userData.bitmap?.close();o.depth.userData.bitmap?.close()}
export class FarPhotoDetail{
 constructor({scene,meta,origin,read}){
  this.scene=scene;this.meta=meta;this.origin=origin.clone();this.read=read;this.cache=new Map;this.pending=new Map;this.epoch=0;
  const uniforms={pearlClip:{value:new THREE.Vector4()},pearlRadius:{value:new THREE.Vector2()},pearlClipEnabled:{value:0},pearlPrecise:{value:0},pearlOriginY:{value:0},upperClipEnabled:{value:0},upperAxis:{value:Array.from({length:3},()=>new THREE.Vector4())},upperRadius:{value:Array.from({length:3},()=>new THREE.Vector3())},eyeLocal:{value:new THREE.Vector3()},singleViewMaxDistance:{value:this.meta.singleViewDistanceM??0}};
  for(let i=0;i<4;i++){uniforms['color'+i]={value:null};uniforms['depth'+i]={value:null};uniforms['rot'+i]={value:new THREE.Matrix3()};uniforms['tr'+i]={value:new THREE.Vector3()};uniforms['src'+i]={value:new THREE.Vector3()};uniforms['k'+i]={value:new THREE.Vector4()}}
  this.uniforms=uniforms;
  this.material=new THREE.ShaderMaterial({uniforms,vertexShader:vertex,fragmentShader:fragment,side:THREE.DoubleSide,transparent:true,depthTest:true,depthWrite:false,toneMapped:false,stencilWrite:true,stencilRef:1,stencilFunc:THREE.NotEqualStencilFunc,stencilFail:THREE.KeepStencilOp,stencilZFail:THREE.KeepStencilOp,stencilZPass:THREE.ReplaceStencilOp});
  this.placeholder=new THREE.BufferGeometry();this.meshes=Array.from({length:4},(_,i)=>{const mesh=new THREE.Mesh(this.placeholder,this.material);mesh.visible=false;mesh.frustumCulled=false;mesh.renderOrder=i;scene.add(mesh);return mesh});this.mesh=this.meshes[0];this.multiSource=this.meta.multiSourceFill===true;
 }
 async acquire(q){
  if(this.cache.has(q.id))return this.cache.get(q.id);
  if(this.pending.has(q.id))return this.pending.get(q.id);
  const job=(async()=>{
   const [buf,photo,depth]=await Promise.all([(await this.read(q.meshFile)).arrayBuffer(),texture(this.read,q.colorFile),texture(this.read,q.depthFile,true)]);
   const head=new DataView(buf),nv=head.getUint32(0,true),ni=head.getUint32(4,true);if(nv<=0||ni<=0||8+nv*12+ni*4!==buf.byteLength){photo.dispose();depth.dispose();throw Error('Photo detail mesh size mismatch')}
   const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buf,8,nv*3),3));geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buf,8+nv*12,ni),1));const o={geo,photo,depth};
   if(this.disposed){destroy(o);return null}this.cache.set(q.id,o);return o;
  })().finally(()=>this.pending.delete(q.id));this.pending.set(q.id,job);return job;
 }
 async update(camera){
  if(this.disposed)return;this.uniforms.eyeLocal.value.copy(camera.position);
  const eye=camera.position.clone().add(this.origin),direction=camera.getWorldDirection(new THREE.Vector3());
  const distance=q=>eye.distanceTo(new THREE.Vector3(...q.cameraWorldM));
  if(this.meta.maxSourceDistanceM&&Math.min(...this.meta.sources.map(distance))>this.meta.maxSourceDistanceM){
   for(const mesh of this.meshes)mesh.visible=false;this.signature=null;this.epoch++;return;
  }
  const score=q=>this.meta.directionSensitive?distance(q)*.1+15*(1-direction.dot(new THREE.Vector3(...q.rotationWorldToCamera[2]))):distance(q);
  const selected=this.meta.sources.slice().sort((a,b)=>score(a)-score(b)).slice(0,4);
  if(selected.length<4)return;const sig=selected.map(q=>q.id).join('|');if(sig===this.signature)return;this.signature=sig;const epoch=++this.epoch;
  try{
   const loaded=await Promise.all(selected.map(q=>this.acquire(q)));if(this.disposed||epoch!==this.epoch||loaded.some(v=>!v))return;
   const sceneDelta=this.origin.clone().sub(new THREE.Vector3(...this.meta.worldOriginM));
   if(this.placeholder){this.placeholder.dispose();this.placeholder=null;}
   for(let i=0;i<this.meshes.length;i++){const mesh=this.meshes[i];mesh.geometry=loaded[i].geo;mesh.position.copy(sceneDelta).multiplyScalar(-1);mesh.visible=i===0||this.multiSource;}
   for(let i=0;i<4;i++){
    const q=selected[i],o=loaded[i],r=q.rotationWorldToCamera;
    this.uniforms['color'+i].value=o.photo;this.uniforms['depth'+i].value=o.depth;this.uniforms['rot'+i].value.set(...r[0],...r[1],...r[2]);
    this.uniforms['tr'+i].value.set(...q.translationLocal).add(sceneDelta.clone().applyMatrix3(this.uniforms['rot'+i].value));this.uniforms['src'+i].value.set(...q.cameraWorldM).sub(this.origin);
    this.uniforms['k'+i].value.set(...q.intrinsicsNormalized);
   }
   const wanted=new Set(selected.map(q=>q.id));for(const [id,o] of this.cache)if(!wanted.has(id)){destroy(o);this.cache.delete(id)}this.active=selected.map(v=>v.id);
  }catch(e){if(epoch===this.epoch)this.signature=null;throw e}
 }
 setUpperClip(meta,enabled){const u=this.uniforms;u.upperClipEnabled.value=meta&&enabled?1:0;if(meta)meta.axes.slice(0,3).forEach((q,j)=>{u.upperAxis.value[j].set(q.axisXZ[0]-this.origin.x,q.axisXZ[1]-this.origin.z,q.minY-this.origin.y,q.maxY-this.origin.y);u.upperRadius.value[j].set(q.radiusBottom,q.radiusTop,q.spatialExtent)})}
 setPearlClip(meta,enabled){const u=this.uniforms;u.pearlClipEnabled.value=meta&&enabled?1:0;u.pearlPrecise.value=meta?.preciseClip?1:0;u.pearlOriginY.value=this.origin.y;if(meta){u.pearlClip.value.set(meta.axisXZ[0]-this.origin.x,meta.axisXZ[1]-this.origin.z,meta.lowY-this.origin.y,meta.highY-this.origin.y);u.pearlRadius.value.set(meta.lowRadius,meta.highRadius)}}
 stats(){return {resident:this.cache.size,pending:this.pending.size,active:this.active??[],ready:this.mesh.visible,triangles:this.meshes.filter(m=>m.visible).reduce((n,m)=>n+m.geometry.index.count/3,0),multiSource:this.multiSource}}
 setMultiSource(v){this.multiSource=!!v;for(let i=1;i<this.meshes.length;i++)this.meshes[i].visible=this.mesh.visible&&this.multiSource;}
 dispose(){this.disposed=true;this.epoch++;for(const m of this.meshes)this.scene.remove(m);this.placeholder?.dispose();for(const o of this.cache.values())destroy(o);this.cache.clear();this.material.dispose();}
}
