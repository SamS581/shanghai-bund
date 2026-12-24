// Physically located dusk environment. Sky and water source color from actual
// training images; water plane/elevation and unobserved fill are inferred.
import * as THREE from 'three';
export function createSky(scene,texture){
 const mesh=new THREE.Mesh(new THREE.SphereGeometry(2800,48,32),new THREE.ShaderMaterial({
  uniforms:{skyTex:{value:texture}},side:THREE.BackSide,depthWrite:false,depthTest:false,toneMapped:false,
  vertexShader:'varying vec3 localRay;void main(){localRay=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
  fragmentShader:'varying vec3 localRay;uniform sampler2D skyTex;void main(){vec3 r=normalize(localRay);float u=fract(atan(r.x,-r.z)/6.28318530718+1.),v=.5+asin(clamp(r.y,-1.,1.))/3.14159265;gl_FragColor=vec4(texture2D(skyTex,vec2(u,v)).rgb,1.);}'
 }));mesh.frustumCulled=false;mesh.renderOrder=-100;scene.add(mesh);
 return {update(camera){mesh.position.copy(camera.position)},dispose(){scene.remove(mesh);mesh.geometry.dispose();mesh.material.dispose();texture.dispose();texture.userData.bitmap?.close()}};
}
export async function readTexture(read,name,{repeat=false}={}){
 const bitmap=await createImageBitmap(await read(name),{imageOrientation:'flipY'});const tex=new THREE.Texture(bitmap);
 tex.colorSpace=THREE.NoColorSpace;tex.minFilter=THREE.LinearMipmapLinearFilter;tex.magFilter=THREE.LinearFilter;tex.wrapS=THREE.RepeatWrapping;tex.wrapT=repeat?THREE.RepeatWrapping:THREE.ClampToEdgeWrapping;tex.needsUpdate=true;tex.userData.bitmap=bitmap;return tex;
}
const waterFragment=`
 varying vec3 worldLocal;
 uniform sampler2D raw0,raw1,raw2,tile,skyTex;
 uniform vec3 source0,source1,source2,origin,eyeLocal;
 uniform mat3 rot0,rot1,rot2;uniform vec3 available;
 uniform float elapsed,alternateLighting;uniform vec3 alternateWaterTint;
 vec2 panoUV(vec3 r){return vec2(fract(atan(r.x,-r.z)/6.28318530718+1.),.5+asin(clamp(r.y,-1.,1.))/3.14159265);}
 vec4 riverSample(sampler2D image,vec3 source,mat3 R){
  vec3 delta=worldLocal-source,w=normalize(delta),r=R*w;vec4 q=texture2D(image,panoUV(r));
  float dist=length(delta.xz);
  q.a=smoothstep(38.,65.,dist)*(1.-smoothstep(480.,610.,dist))*smoothstep(.20,.45,w.x)*smoothstep(.006,.016,-w.y)*smoothstep(.95,.995,q.a);
  return q;
 }
 float agreement(vec4 a,vec4 b){vec3 d=abs(a.rgb-b.rgb);return min(a.a,b.a)*(1.-smoothstep(.035,.13,max(max(d.r,d.g),d.b)));}
 void main(){
  vec3 p=worldLocal+origin;vec3 d=normalize(worldLocal-eyeLocal);float distance=length((worldLocal-eyeLocal).xz);
  vec3 reflected=vec3(d.x,abs(d.y),d.z);
  vec2 rippleUV=p.xz/6.5+vec2(elapsed*.006,-elapsed*.003);
  vec3 rip=texture2D(tile,rippleUV).rgb;
  vec3 refl=texture2D(skyTex,panoUV(reflected)).rgb;
  // Smooth fallback at the horizon (not a literal captured reflection).
  vec3 fallback=mix(rip, mix(rip*.75,refl*.67,.42),smoothstep(55.,300.,distance));
  if(alternateLighting>.5){vec3 alt=mix(rip*alternateWaterTint,refl*.65,smoothstep(35.,400.,distance)*.32);gl_FragColor=vec4(alt,1.);return;}
  vec4 a=riverSample(raw0,source0,rot0);a.a*=available.x;
  vec4 b=riverSample(raw1,source1,rot1);b.a*=available.y;
  vec4 c=riverSample(raw2,source2,rot2);c.a*=available.z;
  float ab=agreement(a,b),ac=agreement(a,c),bc=agreement(b,c),den=2.*(ab+ac+bc);
  vec3 actual=((a.rgb+b.rgb)*ab+(a.rgb+c.rgb)*ac+(b.rgb+c.rgb)*bc)/max(den,1.e-5);
  float support=max(ab,max(ac,bc));
  float blend=smoothstep(.08,.65,support)*smoothstep(24.,65.,distance);
  vec3 single=(a.rgb*a.a+b.rgb*b.a+c.rgb*c.a)/max(a.a+b.a+c.a,1.e-5);
  float singleWeight=.35*clamp(a.a+b.a+c.a,0.,1.)*(1.-blend);
  gl_FragColor=vec4(mix(mix(fallback,actual,blend),single,singleWeight),1.);
 }`;
export class PhotoWaterLayer{
 constructor({scene,origin,edge,zmin,zmax,sources,read,waterTile,skyTex}){
  this.scene=scene;this.origin=origin.clone();this.sources=sources;this.read=read;this.loaded=new Map();this.pending=new Map();this.wanted=new Set();this.epoch=0;this.waterTile=waterTile;
  const vertices=[],indices=[],lo=zmin-700,hi=zmax+700,N=Math.ceil((hi-lo)/5);
  for(let i=0;i<=N;i++){const z=THREE.MathUtils.lerp(lo,hi,i/N),x=edge(THREE.MathUtils.clamp(z,zmin,zmax))-.12;vertices.push(x-origin.x,-5.6-origin.y,z-origin.z,1600-origin.x,-5.6-origin.y,z-origin.z);if(i<N){let k=2*i;indices.push(k,k+2,k+1,k+1,k+2,k+3)}}
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geo.setIndex(indices);
  this.uniforms={raw0:{value:waterTile},raw1:{value:waterTile},raw2:{value:waterTile},source0:{value:new THREE.Vector3()},source1:{value:new THREE.Vector3()},source2:{value:new THREE.Vector3()},rot0:{value:new THREE.Matrix3()},rot1:{value:new THREE.Matrix3()},rot2:{value:new THREE.Matrix3()},available:{value:new THREE.Vector3()},tile:{value:waterTile},skyTex:{value:skyTex},origin:{value:origin.clone()},eyeLocal:{value:new THREE.Vector3()},elapsed:{value:0},alternateLighting:{value:0},alternateWaterTint:{value:new THREE.Vector3(1,1,1)}};
  this.mesh=new THREE.Mesh(geo,new THREE.ShaderMaterial({uniforms:this.uniforms,vertexShader:'varying vec3 worldLocal;void main(){worldLocal=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(worldLocal,1.);}',fragmentShader:waterFragment,side:THREE.DoubleSide,depthWrite:true,toneMapped:false}));
  this.mesh.renderOrder=-8;scene.add(this.mesh);
 }
 async update(camera,t){
  this.uniforms.eyeLocal.value.copy(camera.position);this.uniforms.elapsed.value=t;
  const global=camera.position.clone().add(this.origin),selected=this.sources.slice().sort((a,b)=>Math.abs(a.cameraWorldM[2]-global.z)-Math.abs(b.cameraWorldM[2]-global.z)).slice(0,3);
  const sig=selected.map(v=>v.id).join('|');if(sig===this.signature)return;
  this.signature=sig;const epoch=++this.epoch;this.wanted=new Set(selected.map(v=>v.id));this.uniforms.available.value.set(0,0,0);
  for(const [id,tex] of this.loaded)if(!this.wanted.has(id)){tex.dispose();tex.userData.bitmap?.close();this.loaded.delete(id)}
  try{
   const textures=await Promise.all(selected.map(v=>this.load(v)));
   if(epoch!==this.epoch)return;
   for(let i=0;i<selected.length;i++){const q=selected[i],tex=textures[i];if(!tex)continue;this.uniforms['raw'+i].value=tex;this.uniforms['source'+i].value.set(...q.cameraWorldM).sub(this.origin);const R=q.rotationCameraToWorld;this.uniforms['rot'+i].value.set(R[0][0],R[1][0],R[2][0],R[0][1],R[1][1],R[2][1],R[0][2],R[1][2],R[2][2]);this.uniforms.available.value.setComponent(i,1)}
  }catch(e){if(epoch===this.epoch)this.signature=null;throw e}
 }
 async load(q){
  if(this.loaded.has(q.id))return this.loaded.get(q.id);if(this.pending.has(q.id))return this.pending.get(q.id);
  const job=(async()=>{const tex=await readTexture(this.read,q.file);if(!this.wanted.has(q.id)){tex.dispose();tex.userData.bitmap?.close();return null}this.loaded.set(q.id,tex);return tex})().finally(()=>this.pending.delete(q.id));
  this.pending.set(q.id,job);return job;
 }
 setLighting(mode,tex,tint){this.uniforms.skyTex.value=tex;this.uniforms.alternateLighting.value=mode==='dusk'?0:1;this.uniforms.alternateWaterTint.value.set(...(tint??[1,1,1]))}
 stats(){return {resident:this.loaded.size,pending:this.pending.size,ids:[...this.loaded.keys()],ready:this.uniforms.available.value.toArray()}}
 dispose(){this.wanted.clear();++this.epoch;this.scene.remove(this.mesh);this.mesh.geometry.dispose();this.mesh.material.dispose();for(const t of this.loaded.values()){t.dispose();t.userData.bitmap?.close()}this.loaded.clear();this.waterTile.dispose();this.waterTile.userData.bitmap?.close()}
}
