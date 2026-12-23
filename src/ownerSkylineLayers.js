import * as THREE from 'three';
import meta from '../data/reconstruction/owner-skyline-layers.json' with {type:'json'};
import {assetUrl} from './assets.js';
// Five camera-conditioned 3D surfaces; measured cells retained and missing
// depth estimated from documented footprint priors. Unlike a screen quad,
// every vertex has a metric coordinate in the shared map reference frame.
export async function buildOwnerSkylineLayers(scene){
 const loader=new THREE.TextureLoader(),surfaces=[];
 for(let i=0;i<meta.views.length;i++){
  const v=meta.views[i],[w,h]=v.grid,[,top]=v.crop;
  const [photo,depth]=await Promise.all(['color','depth'].map(k=>loader.loadAsync(assetUrl('owner-skyline/layer-'+i+'-'+k+'.webp'))));
  photo.colorSpace=THREE.SRGBColorSpace;photo.anisotropy=8;depth.colorSpace=THREE.NoColorSpace;depth.minFilter=depth.magFilter=THREE.NearestFilter;depth.generateMipmaps=false;
  const cv=document.createElement('canvas');cv.width=w;cv.height=h;const ctx=cv.getContext('2d',{willReadFrequently:true});ctx.drawImage(depth.image,0,0);const raw=ctx.getImageData(0,0,w,h).data,P=[],UV=[],D=[],OK=[],M=[],F=[],G=[],Full=[],R=v.worldToCamera,C=v.cameraLocalM,K=v.K;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   const k=y*w+x,p=k*4,d=(raw[p]*256+raw[p+1])*.1,r=[(x-K[0][2])/K[0][0],(y+top-K[1][2])/K[1][1],1];
   const pos=[0,1,2].map(j=>C[j]+d*r.reduce((s,n,k)=>s+n*R[k][j],0));const vr=v.verticalRegistration;pos[1]=C[1]+(pos[1]-C[1]-vr.slopeCorrection*Math.hypot(pos[0]-C[0],pos[2]-C[2]))*vr.heightScale;P.push(...pos);UV.push((x+.25)/w,1-(y+.25)/h);D.push(d);OK.push(raw[p+2]>0);M.push(raw[p+2]>250);
  }
  function tri(a,b,c){const min=Math.min(D[a],D[b],D[c]),max=Math.max(D[a],D[b],D[c]);if(OK[a]||OK[b]||OK[c])Full.push(a,b,c);if(OK[a]&&OK[b]&&OK[c]&&max-min<Math.max(45,.12*min)){F.push(a,b,c);if(M[a]&&M[b]&&M[c])G.push(a,b,c)}}
  for(let y=0;y<h-1;y++)for(let x=0;x<w-1;x++){const a=y*w+x,b=a+1,c=a+w,d=c+1;tri(a,c,b);tri(b,c,d);}
  const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(P,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));geo.setIndex(F);geo.computeBoundingSphere();
  const measuredGeo=geo.clone();measuredGeo.setIndex(G);const backupGeo=geo.clone();const backupPos=P.map((v,j)=>C[j%3]+(v-C[j%3])*1.008);backupGeo.setAttribute('position',new THREE.Float32BufferAttribute(backupPos,3));backupGeo.setIndex(Full);
  const uniforms={primaryMap:{value:photo},primaryR:{value:new THREE.Matrix3()},primaryC:{value:new THREE.Vector3()},primaryK:{value:new THREE.Vector4()},primarySize:{value:new THREE.Vector2()},isSecondary:{value:0},primaryVertical:{value:new THREE.Vector2(v.verticalRegistration.slopeCorrection,v.verticalRegistration.heightScale)}};
  const mat=new THREE.MeshBasicMaterial({map:photo,transparent:false,alphaTest:.38,toneMapped:false,side:THREE.DoubleSide,fog:false});
  mat.onBeforeCompile=shader=>{
   Object.assign(shader.uniforms,uniforms);
   shader.vertexShader=shader.vertexShader.replace('#include <common>','#include <common>\nvarying vec3 ownWorld;').replace('#include <project_vertex>','#include <project_vertex>\nownWorld=(modelMatrix*vec4(transformed,1.)).xyz;');
   shader.fragmentShader=shader.fragmentShader.replace('#include <common>',`#include <common>
   varying vec3 ownWorld;uniform sampler2D primaryMap;uniform mat3 primaryR;uniform vec3 primaryC;uniform vec4 primaryK;uniform vec2 primarySize;uniform float isSecondary;uniform vec2 primaryVertical;`)
   .replace('#include <alphatest_fragment>',`#include <alphatest_fragment>
    if(isSecondary>.5){
     vec3 original=ownWorld;original.y=primaryC.y+(ownWorld.y-primaryC.y)/primaryVertical.y+primaryVertical.x*length(ownWorld.xz-primaryC.xz);vec3 q=primaryR*(original-primaryC);vec2 px=q.xy/max(q.z,.001)*primaryK.xy+primaryK.zw;vec2 uv=vec2(px.x/primarySize.x,1.-px.y/primarySize.y);
     if(q.z>0.&&all(greaterThan(uv,vec2(0.)))&&all(lessThan(uv,vec2(1.)))&&texture2D(primaryMap,uv).a>.22)discard;
    }`);
  };
  mat.customProgramCacheKey=()=> 'owner-skyline-layer-v1';
  const mesh=new THREE.Mesh(geo,mat);mesh.frustumCulled=false;mesh.visible=false;scene.add(mesh);const backup=new THREE.Mesh(backupGeo,mat);backup.visible=false;backup.frustumCulled=false;scene.add(backup);
  surfaces.push({mesh,backup,geo,measuredGeo,photo,R:new THREE.Matrix3().set(...R.flat()),C:new THREE.Vector3(...C),K:new THREE.Vector4(K[0][0],K[1][1],K[0][2],K[1][2]-top),size:new THREE.Vector2(w,h),vertical:new THREE.Vector2(v.verticalRegistration.slopeCorrection,v.verticalRegistration.heightScale),uniforms,triangles:F.length/3,measured:G.length/3});
 }
 let primary=0,secondary=1,raw=false,fill=true;
 return {update(camera){
   const near=surfaces.map((s,i)=>({i,d:s.C.distanceTo(camera.position)})).sort((a,b)=>a.d-b.d);primary=near[0].i;secondary=near[1].i;const p=surfaces[primary];
   for(let i=0;i<surfaces.length;i++){const s=surfaces[i];s.mesh.visible=i===primary||fill&&!raw&&i===secondary;s.mesh.geometry=raw?s.measuredGeo:s.geo;s.backup.visible=s.mesh.visible&&!raw;
    s.uniforms.isSecondary.value=+(i!==primary);s.uniforms.primaryMap.value=p.photo;s.uniforms.primaryR.value=p.R;s.uniforms.primaryC.value=p.C;s.uniforms.primaryK.value=p.K;s.uniforms.primarySize.value=p.size;s.uniforms.primaryVertical.value=p.vertical;}
 },raw(v){raw=v},fill(v){fill=v},stats(){return {views:surfaces.length,primary,secondary,raw,triangles:surfaces.map(v=>v.triangles),measuredTriangles:surfaces.map(v=>v.measured),sourceSamples:meta.views.reduce((s,v)=>s+v.measured,0),estimatedSamples:meta.views.reduce((s,v)=>s+v.inferred,0)}}};
}
