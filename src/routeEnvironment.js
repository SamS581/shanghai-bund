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
 uniform sampler2D raw0,raw1,raw2,tile,skyTex,reflection0,reflection1,alternateRipple;
 uniform float alternateRippleReady,alternateRippleScale,alternateRippleStrength;
 uniform vec3 source0,source1,source2,origin,eyeLocal;
 uniform mat3 rot0,rot1,rot2;uniform vec3 available;
 uniform float elapsed,alternateLighting,reflectionReady,reflectionMix,reflectionFitReady,duskDirectionalMix;
 uniform vec3 nearWaterCoeff[8],nearWaterTileMean; uniform float nearWaterFitReady;
 uniform vec3 sunnyWaterCoeff[8]; uniform float sunnyWaterReady; uniform vec3 fittedAmbient,fittedIncidence;uniform mat3 fittedColorMatrix;uniform vec3 alternateWaterTint;
 vec2 panoUV(vec3 r){return vec2(fract(atan(r.x,-r.z)/6.28318530718+1.),.5+asin(clamp(r.y,-1.,1.))/3.14159265);}
 vec4 riverSample(sampler2D image,vec3 source,mat3 R){
  vec3 delta=worldLocal-source,w=normalize(delta);
  // A distant skyline reflection is angular, not a fixed moving-water
  // texture. Approximate far virtual reflection parallax, retaining the
  // physical point-projection for nearer water.
  if(duskDirectionalMix>0.){
   vec3 eyeRay=normalize(worldLocal-eyeLocal),farRay=normalize(eyeLocal+eyeRay*900.-source);
   float blend=duskDirectionalMix*smoothstep(40.,100.,length((worldLocal-eyeLocal).xz));
   w=normalize(mix(w,farRay,blend));
  }
  vec3 r=R*w;vec4 q=texture2D(image,panoUV(r));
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
  if(nearWaterFitReady>.5){
   float n=clamp(abs(d.y),0.,1.),v=d.z,z=clamp((eyeLocal.z+origin.z-40.)/260.,-1.,1.);
   vec3 fit=nearWaterCoeff[0]+nearWaterCoeff[1]*n+nearWaterCoeff[2]*n*n+nearWaterCoeff[3]*v+nearWaterCoeff[4]*v*v+nearWaterCoeff[5]*n*v+nearWaterCoeff[6]*z+nearWaterCoeff[7]*n*z;
   fit=clamp(fit+(rip-nearWaterTileMean)*.65,0.,1.);
   float w=smoothstep(13.,18.,distance)*(1.-smoothstep(54.,90.,distance))*smoothstep(.38,.55,d.x);
   fallback=mix(fallback,fit,w);
  }
  if(alternateLighting>.5){
   vec3 alt=mix(rip*alternateWaterTint,refl*.65,smoothstep(35.,400.,distance)*.32);
   if(reflectionReady>.5){
    // Mirror the incoming ray with a shallow animated surface normal.
    // The probe contains only the same learned 3D far field, rendered from a
    // mirrored eye below the water; the sky remains independently sampled.
    float a=sin(p.x*.22+p.z*.84+elapsed*1.1),b=sin(p.x*.62-p.z*.18-elapsed*.73);
    vec3 perturb=normalize(vec3(a*.008,1.,b*.012));
    vec3 r=reflect(d,perturb);
    vec2 uv=panoUV(normalize(r));
    vec4 r0=texture2D(reflection0,uv),r1=texture2D(reflection1,uv);
    vec4 q=mix(vec4(r0.rgb*r0.a,r0.a),vec4(r1.rgb*r1.a,r1.a),reflectionMix);
    // Roughness spreads narrow lamps vertically, not through subject geometry.
    vec4 s0=texture2D(reflection0,uv+vec2(0.,.006)),s1=texture2D(reflection1,uv+vec2(0.,.006));
    vec4 sm=mix(vec4(s0.rgb*s0.a,s0.a),vec4(s1.rgb*s1.a,s1.a),reflectionMix);
    q=q*.7+sm*.3;
    float fresnel=.10+.9*pow(1.-clamp(abs(d.y),0.,1.),5.);
    float strength=fresnel*smoothstep(20.,75.,distance)*(1.-smoothstep(460.,700.,distance));
    if(reflectionFitReady>.5){
     // Owner-verified low-frequency reflectance fit. Probe stores
     // premultiplied skyline radiance; no moving-water photo is embedded.
     vec4 ax0=texture2D(reflection0,uv+vec2(.003,0.)),ax1=texture2D(reflection1,uv+vec2(.003,0.));
     vec4 bx0=texture2D(reflection0,uv-vec2(.003,0.)),bx1=texture2D(reflection1,uv-vec2(.003,0.));
     vec4 ay0=texture2D(reflection0,uv+vec2(0.,.006)),ay1=texture2D(reflection1,uv+vec2(0.,.006));
     vec4 by0=texture2D(reflection0,uv-vec2(0.,.006)),by1=texture2D(reflection1,uv-vec2(0.,.006));
     vec3 blurred=q.rgb*.4+
       mix(ax0.rgb*ax0.a,ax1.rgb*ax1.a,reflectionMix)*.1+
       mix(bx0.rgb*bx0.a,bx1.rgb*bx1.a,reflectionMix)*.1+
       mix(ay0.rgb*ay0.a,ay1.rgb*ay1.a,reflectionMix)*.2+
       mix(by0.rgb*by0.a,by1.rgb*by1.a,reflectionMix)*.2;
     float n=clamp(abs(d.y),0.,1.);float f0=.02+.98*pow(1.-n,5.);
     vec3 fitted=fittedAmbient+fittedIncidence*n+fittedColorMatrix*(blurred*f0);
     // Small actual-water ripple brightness modulation; smooth photometric
     // model predicts low-frequency radiance, not moving wave samples.
     float ripple=clamp((rip.r+rip.g+rip.b)/3.,.15,.9);
     alt=clamp(fitted*(.80+.42*ripple),0.,1.);
    }else{
     alt=alt*(1.-strength*q.a*.45)+q.rgb*strength*.55;
    }
   }
   if(sunnyWaterReady>.5){
    float n=clamp(abs(d.y),0.,1.),v=d.z,z=clamp((eyeLocal.z+origin.z-40.)/260.,-1.,1.);
    vec3 fit=sunnyWaterCoeff[0]+sunnyWaterCoeff[1]*n+sunnyWaterCoeff[2]*n*n+sunnyWaterCoeff[3]*v+sunnyWaterCoeff[4]*v*v+sunnyWaterCoeff[5]*n*v+sunnyWaterCoeff[6]*z+sunnyWaterCoeff[7]*n*z;
    float w=smoothstep(8.,15.,distance)*(1.-smoothstep(140.,230.,distance))*smoothstep(.35,.55,d.x);
    alt=mix(alt,clamp(fit,0.,1.),w);
   }
   if(alternateRippleReady>.5){
    // Actual training-water high-frequency residual, rectified to metres.
    // Two nonidentical drifting UV samples suppress repeated seam patterns.
    vec2 uvA=p.xz/alternateRippleScale+vec2(elapsed*.018,-elapsed*.011);
    vec2 uvB=mat2(.8,.6,-.6,.8)*p.xz/(alternateRippleScale*.79)+vec2(-elapsed*.008,elapsed*.013);
    vec3 wave=(texture2D(alternateRipple,uvA).rgb-.5)*.72+(texture2D(alternateRipple,uvB).rgb-.5)*.48;
    float detail=1.-smoothstep(185.,440.,distance);
    alt+=wave*alternateRippleStrength*detail;
   }
   gl_FragColor=vec4(clamp(alt,0.,1.),1.);return;
  }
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
 constructor({scene,origin,edge,zmin,zmax,sources,read,waterTile,skyTex,oppositeBankProfile,nearWaterFit,duskDirectionalMix=0,detailedEdgeRange=null,contextEdge=false}){
  this.scene=scene;this.origin=origin.clone();this.sources=sources;this.read=read;this.loaded=new Map();this.pending=new Map();this.wanted=new Set();this.epoch=0;this.waterTile=waterTile;this.alternateRipple=null;this.reflectionProbes=[];this.activeReflectionMode=0;
  const vertices=[],indices=[],landVertices=[],lo=zmin-700,hi=zmax+700,N=Math.ceil((hi-lo)/5);
  const bank=(z)=>{if(!oppositeBankProfile?.length)return 1600;let i=0;while(i<oppositeBankProfile.length-2&&oppositeBankProfile[i+1][0]<z)i++;const a=oppositeBankProfile[i],b=oppositeBankProfile[i+1];return THREE.MathUtils.lerp(a[1],b[1],THREE.MathUtils.clamp((z-a[0])/(b[0]-a[0]),0,1))};
  const ranges=detailedEdgeRange?(Array.isArray(detailedEdgeRange[0])?detailedEdgeRange:[detailedEdgeRange]):[];
  const zs=[];for(let i=0;i<N;i++){const a=THREE.MathUtils.lerp(lo,hi,i/N),b=THREE.MathUtils.lerp(lo,hi,(i+1)/N),n=ranges.some(r=>b>=r[0]-1&&a<=r[1]+1)?Math.ceil((b-a)/.20):1;for(let j=0;j<n;j++)zs.push(THREE.MathUtils.lerp(a,b,j/n))}zs.push(hi);
  for(let i=0;i<zs.length;i++){const z=zs[i],x=edge(contextEdge?z:THREE.MathUtils.clamp(z,zmin,zmax))-.12,far=Math.max(x+20,bank(z));vertices.push(x-origin.x,-5.6-origin.y,z-origin.z,far-origin.x,-5.6-origin.y,z-origin.z);landVertices.push(far-origin.x,-5.61-origin.y,z-origin.z,2500-origin.x,-5.61-origin.y,z-origin.z);if(i<zs.length-1){let k=2*i;indices.push(k,k+2,k+1,k+1,k+2,k+3)}}
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));geo.setIndex(indices);
  this.nearWaterFit=nearWaterFit;this.uniforms={duskDirectionalMix:{value:THREE.MathUtils.clamp(duskDirectionalMix,0,1)},sunnyWaterReady:{value:0},sunnyWaterCoeff:{value:Array.from({length:8},()=>new THREE.Vector3())},alternateRipple:{value:waterTile},alternateRippleReady:{value:0},alternateRippleScale:{value:10},alternateRippleStrength:{value:.25},nearWaterCoeff:{value:Array.from({length:8},(_,i)=>new THREE.Vector3(...(nearWaterFit?.coefficients?.[i]??[0,0,0])))},nearWaterTileMean:{value:new THREE.Vector3(...(nearWaterFit?.tileMeanRGB??[0,0,0]))},nearWaterFitReady:{value:nearWaterFit?.default===true?1:0},raw0:{value:waterTile},raw1:{value:waterTile},raw2:{value:waterTile},source0:{value:new THREE.Vector3()},source1:{value:new THREE.Vector3()},source2:{value:new THREE.Vector3()},rot0:{value:new THREE.Matrix3()},rot1:{value:new THREE.Matrix3()},rot2:{value:new THREE.Matrix3()},available:{value:new THREE.Vector3()},tile:{value:waterTile},skyTex:{value:skyTex},origin:{value:origin.clone()},eyeLocal:{value:new THREE.Vector3()},elapsed:{value:0},alternateLighting:{value:0},alternateWaterTint:{value:new THREE.Vector3(1,1,1)},reflection0:{value:waterTile},reflection1:{value:waterTile},reflectionReady:{value:0},reflectionMix:{value:0},reflectionFitReady:{value:0},fittedAmbient:{value:new THREE.Vector3()},fittedIncidence:{value:new THREE.Vector3()},fittedColorMatrix:{value:new THREE.Matrix3()}};
  this.mesh=new THREE.Mesh(geo,new THREE.ShaderMaterial({uniforms:this.uniforms,vertexShader:'varying vec3 worldLocal;void main(){worldLocal=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(worldLocal,1.);}',fragmentShader:waterFragment,side:THREE.DoubleSide,depthWrite:true,toneMapped:false}));
  this.mesh.renderOrder=-8;scene.add(this.mesh);
  if(oppositeBankProfile?.length){const lg=new THREE.BufferGeometry();lg.setAttribute('position',new THREE.Float32BufferAttribute(landVertices,3));lg.setIndex(indices);this.land=new THREE.Mesh(lg,new THREE.MeshBasicMaterial({color:new THREE.Color(.15,.15,.16),side:THREE.DoubleSide,toneMapped:false}));this.land.renderOrder=-9;scene.add(this.land)}
 }
 async update(camera,t){
  this.uniforms.eyeLocal.value.copy(camera.position);this.uniforms.elapsed.value=t;
  const global=camera.position.clone().add(this.origin);
  if(this.reflectionProbes.length){
   let i=0;while(i<this.reflectionProbes.length-2&&this.reflectionProbes[i+1].cameraWorldM[2]<global.z)i++;
   const a=this.reflectionProbes[i],b=this.reflectionProbes[Math.min(i+1,this.reflectionProbes.length-1)],t=THREE.MathUtils.clamp((global.z-a.cameraWorldM[2])/Math.max(.001,b.cameraWorldM[2]-a.cameraWorldM[2]),0,1);
   this.uniforms.reflection0.value=a.tex;this.uniforms.reflection1.value=b.tex;this.uniforms.reflectionMix.value=t;this.uniforms.reflectionReady.value=1;
  }
  if(this.uniforms.alternateLighting.value>.5)return;
  const selected=this.sources.slice().sort((a,b)=>Math.abs(a.cameraWorldM[2]-global.z)-Math.abs(b.cameraWorldM[2]-global.z)).slice(0,3);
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
 setNearWaterFit(v){this.uniforms.nearWaterFitReady.value=v&&this.nearWaterFit?1:0}
 async setLighting(mode,tex,tint,probes,fit,waterAppearance,sunnyFit=null){
  this.uniforms.sunnyWaterReady.value=mode==='day'&&sunnyFit?.coefficients?1:0; if(sunnyFit?.coefficients)for(let i=0;i<8;i++)this.uniforms.sunnyWaterCoeff.value[i].set(...sunnyFit.coefficients[i]);
  this.uniforms.skyTex.value=tex;this.uniforms.alternateLighting.value=mode==='dusk'?0:1;this.uniforms.alternateWaterTint.value.set(...(tint??[1,1,1]));
  this.uniforms.reflectionReady.value=0;this.uniforms.reflectionFitReady.value=0;
  if(this.land)this.land.material.color.setRGB(...(mode==='night'?[.055,.047,.044]:mode==='day'?[.22,.23,.23]:[.15,.15,.16]));
  if(fit){this.uniforms.fittedAmbient.value.set(...fit.ambientRGB);this.uniforms.fittedIncidence.value.set(...fit.incidenceRGB);const m=fit.reflectionColorMatrix;this.uniforms.fittedColorMatrix.value.set(m[0][0],m[1][0],m[2][0],m[0][1],m[1][1],m[2][1],m[0][2],m[1][2],m[2][2]);this.uniforms.reflectionFitReady.value=1;}
  const epoch=++this.activeReflectionMode;
  this.uniforms.alternateRippleReady.value=0;const oldRipple=this.alternateRipple;this.alternateRipple=null;if(oldRipple){oldRipple.dispose();oldRipple.userData.bitmap?.close()}
  if(mode!=='dusk'&&waterAppearance?.textureFile){const ripple=await readTexture(this.read,waterAppearance.textureFile,{repeat:true});if(epoch!==this.activeReflectionMode){ripple.dispose();ripple.userData.bitmap?.close();return}this.alternateRipple=ripple;this.uniforms.alternateRipple.value=ripple;this.uniforms.alternateRippleScale.value=waterAppearance.scaleM??10;this.uniforms.alternateRippleStrength.value=waterAppearance.strength??.25;this.uniforms.alternateRippleReady.value=1;}
  const current=this.reflectionProbes;this.reflectionProbes=[];for(const p of current){p.tex.dispose();p.tex.userData.bitmap?.close();}
  if(mode!=='dusk'&&probes?.length){
   const settled=await Promise.allSettled(probes.map(async p=>({...p,tex:await readTexture(this.read,p.file)})));
   const loaded=settled.filter(r=>r.status==='fulfilled').map(r=>r.value);
   if(epoch!==this.activeReflectionMode||loaded.length!==probes.length){for(const p of loaded){p.tex.dispose();p.tex.userData.bitmap?.close()}if(epoch===this.activeReflectionMode)throw Error('Reflection probe load incomplete');return}
   this.reflectionProbes=loaded.sort((a,b)=>a.cameraWorldM[2]-b.cameraWorldM[2]);
  }
 }
 stats(){return {resident:this.loaded.size,pending:this.pending.size,ids:[...this.loaded.keys()],ready:this.uniforms.available.value.toArray(),duskDirectionalMix:this.uniforms.duskDirectionalMix.value,reflectionProbes:this.reflectionProbes.length,reflectionReady:this.uniforms.reflectionReady.value,reflectionFitReady:this.uniforms.reflectionFitReady.value,alternateRippleReady:this.uniforms.alternateRippleReady.value,sunnyWaterReady:this.uniforms.sunnyWaterReady.value,oppositeBankMapped:!!this.land}}
 dispose(){this.activeReflectionMode++;if(this.alternateRipple){this.alternateRipple.dispose();this.alternateRipple.userData.bitmap?.close();this.alternateRipple=null}for(const p of this.reflectionProbes){p.tex.dispose();p.tex.userData.bitmap?.close()}this.reflectionProbes=[];this.wanted.clear();++this.epoch;this.scene.remove(this.mesh);this.mesh.geometry.dispose();this.mesh.material.dispose();if(this.land){this.scene.remove(this.land);this.land.geometry.dispose();this.land.material.dispose()}for(const t of this.loaded.values()){t.dispose();t.userData.bitmap?.close()}this.loaded.clear();this.waterTile.dispose();this.waterTile.userData.bitmap?.close()}
}
