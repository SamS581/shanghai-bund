// Local west-facing static surfaces from actual calibrated training photos.
// Their geometry is measured depth with bounded same-class interpolation, not a scan.
import * as THREE from 'three';
const vertex=`varying vec3 pWorld;uniform float photoDepthBias;void main(){pWorld=(modelMatrix*vec4(position,1.)).xyz;vec4 v=viewMatrix*vec4(pWorld,1.);v.xyz*=1.-photoDepthBias;gl_Position=projectionMatrix*v;}`;
const fragment=`
varying vec3 pWorld;
uniform sampler2D photo0,photo1,photo2,depth0,depth1,depth2;
uniform mat3 rot0,rot1,rot2; uniform vec3 tr0,tr1,tr2,src0,src1,src2,eye,tint;
uniform sampler2D nightAtlas; uniform vec4 nightFront[16],nightBasis[16],nightRect[16]; uniform vec2 nightHeight[16];uniform float nightAtlasReady;uniform int nightCount;
uniform vec4 k0,k1,k2; uniform float minD,maxD,baseTol,relativeTol,multi,lightingMode,secondary,sourceDistanceScale;
vec4 sampleView(sampler2D rgb,sampler2D dep,mat3 R,vec3 T,vec4 K,vec3 C){
 vec3 q=R*pWorld+T; if(q.z<minD||q.z>maxD)return vec4(0.);
 vec2 uv=vec2(K.x*q.x/q.z+K.z,1.-(K.y*q.y/q.z+K.w));
 if(min(uv.x,uv.y)<.002||max(uv.x,uv.y)>.998)return vec4(0.);
 vec4 c=texture2D(rgb,uv),d=texture2D(dep,uv);
 float z=(floor(d.r*255.+.5)*256.+floor(d.g*255.+.5))*maxD/65535.;
 float tol=max(baseTol,q.z*relativeTol);
 float a=step(.97,c.a)*step(.8,d.a)*(1.-smoothstep(tol*.55,tol,abs(q.z-z)))*(1.-.55*clamp(d.b*255./20.,0.,1.));
 return vec4(c.rgb,a/(1.+length(eye-C)/sourceDistanceScale));
}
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
 if(pearlDiscard(pWorld,eye))discard;
 if(upperDiscard(pWorld,eye))discard;
 vec4 a=sampleView(photo0,depth0,rot0,tr0,k0,src0),b=sampleView(photo1,depth1,rot1,tr1,k1,src1),c=sampleView(photo2,depth2,rot2,tr2,k2,src2);
 // The primary view actually owns the mesh. Blending is allowed only for
 // photometrically consistent adjacent observations; otherwise retain primary.
 if(secondary>.5){
  // Fill only holes in the closest observation. The second visible view must
  // provide compatible surface depth and color, or the point is distant
  // enough for single-source architecture rather than risky close foliage.
  if(a.a>.07||length(pWorld-eye)<6.)discard;
  bool confirmed=b.a>.07&&c.a>.07&&length(b.rgb-c.rgb)<.23;
  if(!confirmed&&(length(pWorld-eye)<18.||max(b.a,c.a)<.13))discard;
 }
 if(a.a<.07){if(multi<.5)discard;if(b.a<c.a){vec4 tmp=b;b=c;c=tmp;}if(b.a<.07)discard;vec4 tmp=a;a=b;b=tmp;}
 float wb=b.a*(1.-smoothstep(.08,.23,length(a.rgb-b.rgb))),wc=c.a*(1.-smoothstep(.08,.23,length(a.rgb-c.rgb)));
 vec3 col=(a.rgb*a.a+b.rgb*wb+c.rgb*wc)/max(.001,a.a+wb+wc);
 // Approximate exposure/illumination transfer from the actual dusk texture.
 // Preserve warm bright architectural lights at night instead of globally
 // suppressing them; the surface comes from a measured/inferred depth mesh.
 float lum=dot(col,vec3(.299,.587,.114));
 if(lightingMode>1.5){
  vec3 ambient=col*vec3(.25,.25,.29);
  float warm=smoothstep(.025,.24,col.r-col.b);
  float bright=smoothstep(.43,.83,lum);
  float preserve=bright*(.52+.36*warm);
  col=mix(ambient,col*vec3(1.0,.82,.59),preserve);
 }else if(lightingMode>.5){
  vec3 neutral=mix(col,vec3(lum),.15);
  col=clamp(pow(max(neutral,vec3(.0)),vec3(.80))*vec3(1.01,1.02,1.04),0.,1.);
 }
 if(lightingMode>1.5&&nightAtlasReady>.5){
  float best=0.;vec3 bestColor=col;
  for(int j=0;j<16;j++){
   if(j>=nightCount)break;
   vec4 f=nightFront[j],b=nightBasis[j],r=nightRect[j];vec2 v=pWorld.xz-f.xy;
   float u=.5-dot(v,b.xy)/f.z;
   float vv=(pWorld.y-nightHeight[j].x)/max(.1,nightHeight[j].y);
   float dist=abs(dot(v,b.zw));
   if(u<0.||u>1.||vv<0.||vv>1.||dist>f.w)continue;
   vec4 tex=texture2D(nightAtlas,r.xy+r.zw*clamp(vec2(u,vv),.025,.975),3.0);
   float edge=smoothstep(.015,.08,u)*(1.-smoothstep(.92,.985,u))*smoothstep(.015,.08,vv)*(1.-smoothstep(.92,.985,vv));
   float strength=edge*smoothstep(.6,.99,tex.a)*(1.-smoothstep(f.w*.18,f.w,dist));
   if(strength>best){best=strength;bestColor=tex.rgb*(.66+.64*lum);}
  }
  col=mix(col,bestColor,clamp(best*.72,0.,.72));
 }
 gl_FragColor=vec4(col*tint,1.);
}`;
async function tex(read,name,depth=false){
 const bm=await createImageBitmap(await read(name),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});const t=new THREE.Texture(bm);t.colorSpace=THREE.NoColorSpace;t.flipY=false;t.generateMipmaps=!depth;t.minFilter=depth?THREE.NearestFilter:THREE.LinearMipmapLinearFilter;t.magFilter=depth?THREE.NearestFilter:THREE.LinearFilter;t.needsUpdate=true;t.userData.bitmap=bm;return t;
}
function destroy(o){if(!o)return; o.geo.dispose();for(const t of [o.photo,o.depth]){t.dispose();t.userData.bitmap?.close()}}
export class WestPhotoSurfaces{
 constructor({scene,meta,origin,read}){Object.assign(this,{scene,meta,origin:origin.clone(),read});this.cache=new Map();this.pending=new Map();this.epoch=0;this.enabled=meta.default===true;this.mode='dusk';
 const U={pearlClip:{value:new THREE.Vector4()},pearlRadius:{value:new THREE.Vector2()},pearlClipEnabled:{value:0},pearlPrecise:{value:0},pearlOriginY:{value:0},upperClipEnabled:{value:0},upperAxis:{value:Array.from({length:3},()=>new THREE.Vector4())},upperRadius:{value:Array.from({length:3},()=>new THREE.Vector3())},sourceDistanceScale:{value:meta.sourceDistanceScale??7},photoDepthBias:{value:meta.photoDepthBias??0},eye:{value:new THREE.Vector3()},tint:{value:new THREE.Color(1,1,1)},minD:{value:meta.minDepthM??2},maxD:{value:meta.maxDepthM??150},baseTol:{value:meta.maxDepthM>1000?18:.45},relativeTol:{value:meta.maxDepthM>1000?.05:.045},multi:{value:meta.maxDepthM>1000||meta.multiSourceFill?1:0},lightingMode:{value:0},secondary:{value:0},nightAtlas:{value:null},nightAtlasReady:{value:0},nightCount:{value:0},nightFront:{value:Array.from({length:16},()=>new THREE.Vector4())},nightBasis:{value:Array.from({length:16},()=>new THREE.Vector4())},nightRect:{value:Array.from({length:16},()=>new THREE.Vector4())},nightHeight:{value:Array.from({length:16},()=>new THREE.Vector2())}};
 for(let i=0;i<3;i++){U['photo'+i]={value:null};U['depth'+i]={value:null};U['rot'+i]={value:new THREE.Matrix3()};U['tr'+i]={value:new THREE.Vector3()};U['src'+i]={value:new THREE.Vector3()};U['k'+i]={value:new THREE.Vector4()}}
 this.U=U;this.placeholder=new THREE.BufferGeometry();this.material=new THREE.ShaderMaterial({uniforms:U,vertexShader:vertex,fragmentShader:fragment,side:THREE.DoubleSide,depthWrite:true,depthTest:true,toneMapped:false});this.mesh=new THREE.Mesh(this.placeholder,this.material);this.mesh.visible=false;this.mesh.frustumCulled=false;this.mesh.renderOrder=-4;scene.add(this.mesh);this.extraMeshes=[];if(meta.multiSourceFill&&meta.maxDepthM<1000){this.secondaryMaterial=new THREE.ShaderMaterial({uniforms:{...U,secondary:{value:1}},vertexShader:vertex,fragmentShader:fragment,side:THREE.DoubleSide,depthWrite:true,depthTest:true,toneMapped:false})}
 if(meta.maxDepthM>1000||meta.multiSourceFill){for(let i=0;i<2;i++){const mesh=new THREE.Mesh(this.placeholder,this.secondaryMaterial??this.material);mesh.frustumCulled=false;mesh.visible=false;mesh.renderOrder=-3+i;scene.add(mesh);this.extraMeshes.push(mesh)}}
 }
 async prepareNightAtlas(meta){
  if(!meta)return;this.nightAtlasMeta=meta;this.nightAtlasTexture=await tex(this.read,meta.atlasFile);if(this.disposed){this.nightAtlasTexture.dispose();this.nightAtlasTexture.userData.bitmap?.close();return}
  this.U.nightAtlas.value=this.nightAtlasTexture;const rows=meta.rows.slice(0,16);this.U.nightCount.value=rows.length;
  rows.forEach((q,i)=>{this.U.nightFront.value[i].set(q.frontXZ[0]-this.origin.x,q.frontXZ[1]-this.origin.z,q.widthM,q.planeToleranceM);this.U.nightBasis.value[i].set(...q.tangentXZ,...q.eastNormalXZ);this.U.nightRect.value[i].set(...q.rect);this.U.nightHeight.value[i].set(q.baseY-this.origin.y,q.topY-q.baseY)});
  this.setNightAtlas(meta.default===true);
 }
 setNightAtlas(v){this.U.nightAtlasReady.value=v&&this.nightAtlasTexture?1:0}
 async acquire(q){if(this.cache.has(q.id))return this.cache.get(q.id);if(this.pending.has(q.id))return this.pending.get(q.id);
 const job=(async()=>{const [buf,photo,depth]=await Promise.all([(await this.read(q.meshFile)).arrayBuffer(),tex(this.read,q.colorFile),tex(this.read,q.depthFile,true)]);const d=new DataView(buf),nv=d.getUint32(0,true),ni=d.getUint32(4,true);if(nv<=0||ni<=0||8+12*nv+4*ni!==buf.byteLength)throw Error('Invalid west mesh');const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buf,8,nv*3),3));geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buf,8+nv*12,ni),1));const o={geo,photo,depth};if(this.disposed){destroy(o);return null}this.cache.set(q.id,o);return o})().finally(()=>this.pending.delete(q.id));this.pending.set(q.id,job);return job;}
 modeAllowed(){return this.meta.sourceLighting?this.mode===this.meta.sourceLighting:(this.mode==='dusk'||!!this.meta.inferredAlternateLighting)}
 async update(camera){if(this.disposed)return;this.U.eye.value.copy(camera.position);const eye=camera.position.clone().add(this.origin),dist=q=>eye.distanceTo(new THREE.Vector3(...q.cameraWorldM));const forward=camera.getWorldDirection(new THREE.Vector3());const score=q=>dist(q)+(this.meta.headingAware?80*(1-forward.dot(new THREE.Vector3(...q.rotationWorldToCamera[2]))):0);const S=this.meta.sources.slice().sort((a,b)=>score(a)-score(b)).slice(0,3);
 if(!this.enabled||!this.modeAllowed()||!S.length||dist(S[0])>(this.meta.maxSourceDistanceM??8.5)){this.mesh.visible=false;for(const e of this.extraMeshes)e.visible=false;return}
 if(S.length<3)return;const sig=S.map(v=>v.id).join('|');if(sig===this.signature){this.mesh.visible=!!this.active;for(const e of this.extraMeshes)e.visible=this.mesh.visible;return}this.signature=sig;const epoch=++this.epoch;
 try{const objs=await Promise.all(S.map(q=>this.acquire(q)));if(this.disposed||epoch!==this.epoch||objs.some(v=>!v))return;
 const delta=this.origin.clone().sub(new THREE.Vector3(...this.meta.origin));this.mesh.position.copy(delta).multiplyScalar(-1);this.mesh.geometry=objs[0].geo;for(let j=0;j<this.extraMeshes.length;j++){const e=this.extraMeshes[j];e.position.copy(this.mesh.position);e.geometry=objs[j+1].geo;}for(let i=0;i<3;i++){const q=S[i],o=objs[i],r=q.rotationWorldToCamera;this.U['photo'+i].value=o.photo;this.U['depth'+i].value=o.depth;this.U['rot'+i].value.set(...r[0],...r[1],...r[2]);this.U['tr'+i].value.set(...q.translationLocal).add(delta.clone().applyMatrix3(this.U['rot'+i].value));this.U['src'+i].value.set(...q.cameraWorldM).sub(this.origin);this.U['k'+i].value.set(...q.intrinsicsNormalized)}
 this.active=S.map(q=>q.id);const want=new Set(this.active);for(const [id,o] of this.cache)if(!want.has(id)){destroy(o);this.cache.delete(id)}this.mesh.visible=this.enabled&&this.modeAllowed();for(const e of this.extraMeshes)e.visible=this.mesh.visible;
 }catch(e){this.signature=null;throw e}}
 setMode(mode){this.mode=mode;this.U.lightingMode.value=this.meta.sourceLighting===mode?0:mode==='night'?2:mode==='day'?1:0;this.mesh.visible=this.enabled&&this.modeAllowed()&&!!this.active;for(const e of this.extraMeshes)e.visible=this.mesh.visible}
 setEnabled(v){this.enabled=!!v;this.mesh.visible=this.enabled&&this.modeAllowed()&&!!this.active;for(const e of this.extraMeshes)e.visible=this.mesh.visible}
 setUpperClip(meta,enabled){const u=this.U;u.upperClipEnabled.value=meta&&enabled?1:0;if(meta)meta.axes.slice(0,3).forEach((q,j)=>{u.upperAxis.value[j].set(q.axisXZ[0]-this.origin.x,q.axisXZ[1]-this.origin.z,q.minY-this.origin.y,q.maxY-this.origin.y);u.upperRadius.value[j].set(q.radiusBottom,q.radiusTop,q.spatialExtent)})}
 setPearlClip(meta,enabled){const u=this.U;u.pearlClipEnabled.value=meta&&enabled?1:0;u.pearlPrecise.value=meta?.preciseClip?1:0;u.pearlOriginY.value=this.origin.y;if(meta){u.pearlClip.value.set(meta.axisXZ[0]-this.origin.x,meta.axisXZ[1]-this.origin.z,meta.lowY-this.origin.y,meta.highY-this.origin.y);u.pearlRadius.value.set(meta.lowRadius,meta.highRadius)}}
 stats(){return {enabled:this.enabled,visible:this.mesh.visible,nightAtlasEnabled:this.U.nightAtlasReady.value===1,resident:this.cache.size,pending:this.pending.size,active:this.active??[],triangles:this.mesh.visible?[this.mesh,...this.extraMeshes].reduce((s,m)=>s+(m.geometry.index?.count??0)/3,0):0}}
 dispose(){this.disposed=true;this.epoch++;this.scene.remove(this.mesh);for(const e of this.extraMeshes)this.scene.remove(e);this.placeholder.dispose();this.material.dispose();this.secondaryMaterial?.dispose();if(this.nightAtlasTexture){this.nightAtlasTexture.dispose();this.nightAtlasTexture.userData.bitmap?.close()}for(const o of this.cache.values())destroy(o);this.cache.clear()}
}
