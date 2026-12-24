// Physically coherent photo-triangulated (approximate) landmark; real source
// colors on one mesh, depth-checked, 3 resident sources, baked fallback.
// Alternate lighting source sets must be explicitly enabled by a verified manifest.
import * as THREE from 'three';
const vert=`varying vec3 p;varying vec3 base;void main(){base=color;p=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*viewMatrix*vec4(p,1.);}`;
const frag=`
varying vec3 p,base;
uniform sampler2D c0,c1,c2,d0,d1,d2;
uniform mat3 R0,R1,R2;uniform vec3 T0,T1,T2,S0,S1,S2,eye;
uniform vec4 K0,K1,K2;uniform vec3 enabled;
uniform float maxD,requireProjection;
vec4 sampleP(sampler2D photo,sampler2D dept,mat3 R,vec3 T,vec4 K,vec3 C,float sourceEnabled){
 if(sourceEnabled<.5)return vec4(0.);vec3 q=R*p+T;if(q.z<=1.||q.z>=maxD)return vec4(0.);
 vec2 uv=vec2(K.x*q.x/q.z+K.z,1.-(K.y*q.y/q.z+K.w));
 if(min(uv.x,uv.y)<.001||max(uv.x,uv.y)>.999)return vec4(0.);
 vec4 a=texture2D(photo,uv),b=texture2D(dept,uv);
 float depth=(floor(b.r*255.+.5)*256.+floor(b.g*255.+.5))*maxD/65535.;
 float tol=max(3.,q.z*.009);float valid=step(.90,a.a)*step(.95,b.a)*(1.-smoothstep(tol*.65,tol,abs(depth-q.z)));
 return vec4(a.rgb,valid/(1.+length(eye-C)/30.));
}
void main(){
 vec4 a=sampleP(c0,d0,R0,T0,K0,S0,enabled.x),b=sampleP(c1,d1,R1,T1,K1,S1,enabled.y),c=sampleP(c2,d2,R2,T2,K2,S2,enabled.z);
 if(b.a>a.a){vec4 t=a;a=b;b=t;}if(c.a>a.a){vec4 t=a;a=c;c=t;}
 if(a.a<.001){if(requireProjection>.5)discard;gl_FragColor=vec4(base,1.);return;}
 float db=dot(abs(a.rgb-b.rgb),vec3(.333333)),dc=dot(abs(a.rgb-c.rgb),vec3(.333333));
 float wb=b.a*(1.-smoothstep(.05,.20,db)),wc=c.a*(1.-smoothstep(.05,.20,dc));
 vec3 col=(a.rgb*a.a+b.rgb*wb+c.rgb*wc)/max(.001,a.a+wb+wc);gl_FragColor=vec4(col,1.);
}`;
async function texture(read,file,depth){
 const bm=await createImageBitmap(await read(file),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});const t=new THREE.Texture(bm);t.colorSpace=THREE.NoColorSpace;t.flipY=false;t.generateMipmaps=false;t.minFilter=depth?THREE.NearestFilter:THREE.LinearFilter;t.magFilter=t.minFilter;t.needsUpdate=true;t.userData.bitmap=bm;return t;
}
const disposeTexture=t=>{t?.dispose();t?.userData.bitmap?.close()};
export async function createPearlLandmark({scene,origin,read,meta}){
 const bytes=await (await read(meta.file)).arrayBuffer(),d=new DataView(bytes),n=d.getUint32(0,true),i=d.getUint32(4,true);
 if(!n||!i||i%3||8+24*n+4*i!==bytes.byteLength)throw Error('Invalid landmark mesh');
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(bytes,8,3*n),3));g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(bytes,8+12*n,3*n),3));g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes,8+24*n,i),1));g.computeBoundingSphere();
 const U={eye:{value:new THREE.Vector3()},enabled:{value:new THREE.Vector3()},maxD:{value:meta.projection?.maxDepthM??1600},requireProjection:{value:meta.requireProjection?1:0}};
 const neutral=new THREE.DataTexture(new Uint8Array([0,0,0,0]),1,1,THREE.RGBAFormat);neutral.needsUpdate=true;
 for(let j=0;j<3;j++){U['c'+j]={value:neutral};U['d'+j]={value:neutral};U['R'+j]={value:new THREE.Matrix3()};U['T'+j]={value:new THREE.Vector3()};U['S'+j]={value:new THREE.Vector3()};U['K'+j]={value:new THREE.Vector4()}}
 const material=(meta.projection||meta.projectionByVariant)?new THREE.ShaderMaterial({uniforms:U,vertexShader:vert,fragmentShader:frag,vertexColors:true,side:THREE.DoubleSide,toneMapped:false}):new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,toneMapped:false});
 const mesh=new THREE.Mesh(g,material);mesh.position.copy(origin).multiplyScalar(-1);mesh.renderOrder=-7;scene.add(mesh);
 const colors=new Map([['dusk',new Float32Array(g.getAttribute('color').array)]]);
 for(const [key,file] of Object.entries(meta.colorFiles??{})){const b=await (await read(file)).arrayBuffer();if(b.byteLength!==n*12)throw Error('Invalid alternate landmark RGB');colors.set(key,new Float32Array(b))}
 let enabled=meta.default===true,mode='dusk',variant='dusk',epoch=0,signature=null,disposed=false;const cache=new Map(),pending=new Map();const sync=()=>mesh.visible=enabled&&(meta.modes?meta.modes.includes(mode):mode===meta.mode);sync();
 const activeProjection=()=>meta.projectionByVariant?.[variant]??(variant==='dusk'?meta.projection:null);
 function modeVariant(v,overcast){return v==='day'?(overcast?'dayOvercast':'dayClear'):v==='night'?'nightCyan':'dusk'}
 function applyColor(){const col=colors.get(variant)??colors.get('dusk');g.getAttribute('color').array.set(col);g.getAttribute('color').needsUpdate=true}
 
 async function acquire(q){
  if(cache.has(q.id))return cache.get(q.id);if(pending.has(q.id))return pending.get(q.id);
  const job=(async()=>{const [c,d]=await Promise.all([texture(read,q.colorFile,false),texture(read,q.depthFile,true)]);if(disposed){disposeTexture(c);disposeTexture(d);return null}const o={c,d};cache.set(q.id,o);return o})().finally(()=>pending.delete(q.id));pending.set(q.id,job);return job;
 }
 async function update(camera){
  if(disposed)return;U.eye.value.copy(camera.position);const projection=activeProjection();if(!mesh.visible||!projection){U.enabled.value.set(0,0,0);return;}U.maxD.value=projection.maxDepthM??1600;
  const eye=camera.position.clone().add(origin),src=projection.sources.slice().sort((a,b)=>eye.distanceTo(new THREE.Vector3(...a.cameraWorldM))-eye.distanceTo(new THREE.Vector3(...b.cameraWorldM))).slice(0,3);
  const sig=variant+'|'+src.map(x=>x.id).join('|');if(sig===signature)return;signature=sig;const e=++epoch;
  try{const data=await Promise.all(src.map(acquire));if(disposed||e!==epoch||data.some(x=>!x))return;U.enabled.value.set(0,0,0);const delta=origin.clone().sub(new THREE.Vector3(...projection.origin));for(let j=0;j<src.length;j++){const q=src[j],o=data[j],r=q.rotationWorldToCamera;
   U['c'+j].value=o.c;U['d'+j].value=o.d;U['R'+j].value.set(...r[0],...r[1],...r[2]);U['T'+j].value.set(...q.translationLocal).add(delta.clone().applyMatrix3(U['R'+j].value));U['S'+j].value.set(...q.cameraWorldM).sub(origin);U['K'+j].value.set(...q.intrinsicsNormalized);U.enabled.value.setComponent(j,1);
  }
  const want=new Set(src.map(x=>x.id));for(const [id,o] of cache)if(!want.has(id)){disposeTexture(o.c);disposeTexture(o.d);cache.delete(id)}
  }catch(e){signature=null;throw e}
 }
 return {setMode(v,overcast=true){const next=modeVariant(v,overcast);if(mode!==v||variant!==next){mode=v;variant=next;signature=null;++epoch;U.enabled.value.set(0,0,0);applyColor()}sync();if(!mesh.visible)U.enabled.value.set(0,0,0)},setEnabled(v){enabled=!!v;sync()},update,stats:()=>({visible:mesh.visible,vertices:n,triangles:i/3,resident:cache.size,pending:pending.size,projected:!!activeProjection(),variant}),dispose(){disposed=true;++epoch;scene.remove(mesh);g.dispose();material.dispose();neutral.dispose();for(const o of cache.values()){disposeTexture(o.c);disposeTexture(o.d)}cache.clear()}};
}
