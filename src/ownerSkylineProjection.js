import * as THREE from 'three';
import meta from '../data/reconstruction/owner-skyline-dense.json' with {type:'json'};
import {assetUrl} from './assets.js';
// Project owner-authorized static architecture onto actual modeled geometry.
// No billboards: texels must face the source camera and agree with measured
// stereo forward depth (or a tightly bounded lower-confidence interpolation).
export async function createOwnerSkylineProjection(cityNodes){
 const loader=new THREE.TextureLoader(),views=await Promise.all(meta.views.map(async(v,i)=>{
  const [color,depth]=await Promise.all(['color','depth'].map(k=>loader.loadAsync(assetUrl('owner-skyline/view-'+i+'-'+k+'.webp'))));
  color.colorSpace=THREE.SRGBColorSpace;color.anisotropy=8;
  depth.colorSpace=THREE.NoColorSpace;depth.minFilter=depth.magFilter=THREE.NearestFilter;depth.generateMipmaps=false;
  const K=v.K;return {color,depth,R:new THREE.Matrix3().set(...v.worldToCamera.flat()),C:new THREE.Vector3(...v.cameraLocalM),K:new THREE.Vector4(K[0][0],K[1][1],K[0][2],K[1][2]-v.crop[1]),size:new THREE.Vector2(...v.grid),supported:v.supportedPixels,view:i};
 }));
 const uniforms={ownerWeight:{value:new THREE.Vector3(1,0,0)},ownerDebug:{value:0}};
 for(let i=0;i<3;i++){const v=views[i];for(const k of ['color','depth','R','C','K','size'])uniforms['owner'+k+i]={value:v[k]};}
 const built=new Map();let meshes=0;
 const common=`varying vec3 ownWorld;
 uniform vec3 ownerWeight;uniform float ownerDebug;
 `+Array.from({length:3},(_,i)=>`uniform sampler2D ownercolor${i};uniform sampler2D ownerdepth${i};uniform mat3 ownerR${i};uniform vec3 ownerC${i};uniform vec4 ownerK${i};uniform vec2 ownersize${i};`).join('\n')+`
 vec4 ownerSample(sampler2D photo,sampler2D depth,mat3 R,vec3 C,vec4 K,vec2 size,float w,vec3 N){
   vec3 q=R*(ownWorld-C);if(q.z<=0.||w<=.00001)return vec4(0.);
   vec2 px=q.xy/q.z*K.xy+K.zw;vec2 uv=vec2(px.x/size.x,1.-px.y/size.y);
   if(any(lessThan(uv,vec2(0.002)))||any(greaterThan(uv,vec2(.998))))return vec4(0.);
   vec3 d=texture2D(depth,uv).rgb;vec4 col=texture2D(photo,uv);
   float expected=(floor(d.r*255.+.5)*256.+floor(d.g*255.+.5))*.1;
   float tolerance=max(14.,.024*expected);
   float match=1.-smoothstep(tolerance,tolerance*2.,abs(q.z-expected));
   float incident=smoothstep(.01,.24,dot(N,normalize(C-ownWorld)));
   float support=d.b>.98?1.:d.b*.85;
   float blend=w*support*match*incident*col.a;
   return vec4(col.rgb*blend,blend);
 }
 `;
 function material(m){
  const c=m.clone();c.name=m.name+' / owner skyline multi-view projection';
  c.onBeforeCompile=shader=>{
   Object.assign(shader.uniforms,uniforms);
   shader.vertexShader=shader.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 ownWorld;').replace('#include <project_vertex>','#include <project_vertex>\nownWorld=(modelMatrix*vec4(transformed,1.)).xyz;');
   shader.fragmentShader=shader.fragmentShader.replace('#include <common>','#include <common>\n'+common).replace('#include <colorspace_fragment>',`
   if(ownWorld.x>300.) {
     vec3 N=inverseTransformDirection(normal,viewMatrix);
     vec4 a=ownerSample(ownercolor0,ownerdepth0,ownerR0,ownerC0,ownerK0,ownersize0,ownerWeight.x,N);
     vec4 b=ownerSample(ownercolor1,ownerdepth1,ownerR1,ownerC1,ownerK1,ownersize1,ownerWeight.y,N);
     vec4 c=ownerSample(ownercolor2,ownerdepth2,ownerR2,ownerC2,ownerK2,ownersize2,ownerWeight.z,N);
     vec4 s=a+b+c;
     if(ownerDebug>.5)gl_FragColor.rgb=mix(vec3(.10,.13,.17),vec3(.06,.85,.35),clamp(s.a*2.,0.,1.));
     else if(s.a>.0001){vec3 color=s.rgb/s.a;float strength=smoothstep(.02,.65,s.a);gl_FragColor.rgb=mix(gl_FragColor.rgb,color,strength);}
   }
   #include <colorspace_fragment>`);
  };
  c.customProgramCacheKey=()=> 'owner-skyline-projection-2025-v1';return c;
 }
 const box=new THREE.Box3();
 for(const root of cityNodes){root.updateMatrixWorld(true);root.traverse(o=>{
   if(!o.isMesh||Array.isArray(o.material)||!o.material?.isMeshStandardMaterial||o.material.userData?.fixedPhoto)return;
   box.setFromObject(o);if(box.max.x<=300)return;
   if(!built.has(o.material))built.set(o.material,material(o.material));o.material=built.get(o.material);meshes++;
 });}
 let active=[];
 return {update(camera){
   const near=views.map(v=>({v,d:Math.hypot(camera.position.x-v.C.x,camera.position.z-v.C.z)})).sort((a,b)=>a.d-b.d).slice(0,3);
   const weights=near.map(v=>1/(25+v.d)**2),sum=weights.reduce((a,b)=>a+b,0);uniforms.ownerWeight.value.set(...weights.map(w=>w/sum));
   for(let i=0;i<3;i++)for(const k of ['color','depth','R','C','K','size'])uniforms['owner'+k+i].value=near[i].v[k];
   active=near.map(x=>x.v.view);
 },debug(v){uniforms.ownerDebug.value=v?1:0},stats(){return {views:views.length,projectedMeshes:meshes,active,supportedSamples:views.reduce((s,v)=>s+v.supported,0),materialCount:built.size}}};
}
