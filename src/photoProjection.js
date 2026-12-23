import {assetUrl} from './assets.js';
import * as THREE from 'three';
import {referenceViews,applyReference} from './referenceViews.js';

// Render a depth-only proxy of the same city geometry, from the photographic
// camera, once on first use. It rejects texels that would be projected through
// nearer buildings onto hidden or back-facing surfaces.
const DEPTH_NEAR=2, DEPTH_FAR=3500;
function projector(view,texture,renderer,depthScene,occlusion){
 const camera=new THREE.PerspectiveCamera(view.fov,view.width/view.height,DEPTH_NEAR,DEPTH_FAR);
 applyReference(camera,view);camera.updateMatrixWorld(true);
 const width=1024,height=Math.round(width*view.height/view.width);
 const target=new THREE.WebGLRenderTarget(width,height,{depthBuffer:true,stencilBuffer:false,minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter,generateMipmaps:false});
 target.depthTexture=new THREE.DepthTexture(width,height,THREE.UnsignedIntType);
 target.depthTexture.minFilter=target.depthTexture.magFilter=THREE.NearestFilter;
 const old=renderer.getRenderTarget(),shadow=renderer.shadowMap.enabled;
 renderer.shadowMap.enabled=false;
 renderer.setRenderTarget(target);renderer.clear(true,true,true);
 renderer.render(depthScene,camera);
 renderer.setRenderTarget(old);renderer.shadowMap.enabled=shadow;
 return {texture:{value:texture},depth:{value:target.depthTexture},matrix:{value:new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse)},strength:{value:0},position:camera.position.clone(),mask:{value:occlusion?1:0},target};
}
function createDepthScene(cityNodes){
 const depthScene=new THREE.Scene();
 const material=new THREE.MeshBasicMaterial({color:0xffffff,side:THREE.DoubleSide});
 for(const root of cityNodes){
  root.updateMatrixWorld(true);
  root.traverse(mesh=>{
   if(!mesh.isMesh||mesh.material?.userData?.fixedPhoto)return;
   const clone=mesh.isInstancedMesh?mesh.clone(false):new THREE.Mesh(mesh.geometry,material);
   clone.material=material;clone.matrixAutoUpdate=false;clone.matrix.copy(mesh.matrixWorld);
   clone.frustumCulled=mesh.frustumCulled;depthScene.add(clone);
  });
 }
 return {depthScene,material};
}
function projectedMaterial(original,p){
 const m=original.clone();m.name=original.name+' / depth-tested photographic projection';
 m.onBeforeCompile=shader=>{
  Object.assign(shader.uniforms,{bundPhoto:p.texture,bundProjector:p.matrix,bundPhotoDepth:p.depth,bundPhotoStrength:p.strength,bundPhotoCamera:{value:p.position},bundPhotoMask:p.mask});
  shader.vertexShader=shader.vertexShader.replace('#include <common>','#include <common>\nuniform mat4 bundProjector;\nvarying vec4 bundPhotoClip;\nvarying vec3 bundWorldPosition;')
      .replace('#include <project_vertex>','#include <project_vertex>\n vec4 bundWorld = modelMatrix * vec4(transformed, 1.0); bundWorldPosition = bundWorld.xyz; bundPhotoClip = bundProjector * bundWorld;');
  shader.fragmentShader=shader.fragmentShader.replace('#include <common>',`#include <common>
    uniform sampler2D bundPhoto;
    uniform sampler2D bundPhotoDepth;
    uniform float bundPhotoStrength;
    uniform float bundPhotoMask;
    uniform vec3 bundPhotoCamera;
    varying vec4 bundPhotoClip;
    varying vec3 bundWorldPosition;
    float bundLinearDistance(float depth) {
      return 2.0*3500.0 / (3500.0 - depth*(3500.0-2.0));
    }`)
      .replace('#include <colorspace_fragment>',`
        if (bundPhotoClip.w > 0.001 && bundPhotoStrength > 0.001) {
          vec3 projected = bundPhotoClip.xyz / bundPhotoClip.w;
          vec2 uvp = projected.xy * 0.5 + 0.5;
          if (all(greaterThanEqual(uvp,vec2(0.0))) && all(lessThanEqual(uvp,vec2(1.0)))) {
            vec4 sampleColor = texture2D(bundPhoto, uvp);
            float imageDepth = texture2D(bundPhotoDepth, uvp).r;
            float surfaceDepth = projected.z*0.5+0.5;
            float delta = bundLinearDistance(surfaceDepth)-bundLinearDistance(imageDepth);
            // Projection-depth texel footprints widen at long distances; allow
            // a small metric tolerance to avoid stippling across facade edges.
            float tolerance = 0.8 + 0.004*bundPhotoClip.w;
            float visible = 1.0 - smoothstep(tolerance, tolerance*2.5, delta);
            vec3 worldNormal = inverseTransformDirection(normal, viewMatrix);
            float incidence = smoothstep(0.02,0.18,dot(worldNormal,normalize(bundPhotoCamera-bundWorldPosition)));
            float geometryMask = mix(1.0, visible*incidence,bundPhotoMask);
            gl_FragColor.rgb = mix(gl_FragColor.rgb,sampleColor.rgb, sampleColor.a * bundPhotoStrength * geometryMask);
          }
        }
        #include <colorspace_fragment>`);
 };
 m.customProgramCacheKey=()=> 'bund_projected_photo_v2';
 return m;
}

export async function createPhotoProjection(cityNodes,renderer,{occlusion=true}={}){
 const loader=new THREE.TextureLoader();
 const [east,west]=await Promise.all(['pudong','bund'].map(name=>loader.loadAsync(assetUrl('photos/'+name+'.webp'))));
 for(const tex of [east,west]){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const {depthScene,material}=createDepthScene(cityNodes);
 const p={east:projector(referenceViews.pudong,east,renderer,depthScene,occlusion),west:projector(referenceViews.bund,west,renderer,depthScene,occlusion)};
 material.dispose();depthScene.clear();
 const matCache={east:new Map(),west:new Map()},box=new THREE.Box3();
 for (const root of cityNodes){
  root.updateMatrixWorld(true);
  root.traverse(mesh=>{
   if(!mesh.isMesh||Array.isArray(mesh.material)||mesh.material?.userData?.fixedPhoto)return;
   box.setFromObject(mesh);const center=box.getCenter(new THREE.Vector3());
   const bank=center.x>300?'east':'west';
   const cache=matCache[bank];
   if(!cache.has(mesh.material))cache.set(mesh.material,projectedMaterial(mesh.material,p[bank]));
   mesh.material=cache.get(mesh.material);
  });
 }
 return {update(camera,enabled,reference){
    for(const [bank,projection] of Object.entries(p)){
     const matching=(bank==='east'?'pudong':'bund')===reference;
     const dist=projection.position.distanceTo(camera.position);
     projection.strength.value=enabled?(matching?1:Math.max(0,1-dist/145)):0;
    }
 },dispose(){for(const projection of Object.values(p))projection.target.dispose()}};
}
