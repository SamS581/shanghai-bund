import {assetUrl} from './assets.js';
import * as THREE from 'three';
import {referenceViews,applyReference} from './referenceViews.js';

function projector(view,texture){
 const camera=new THREE.PerspectiveCamera(view.fov,view.width/view.height,.08,3500);
 applyReference(camera,view);camera.updateMatrixWorld(true);
 return {texture:{value:texture},matrix:{value:new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse)},strength:{value:0},position:camera.position.clone()};
}

// Samples a real photograph through the calibrated projective camera matrix.
// The scene retains normal 3D geometry, depth testing and movement. The photo
// is a view-dependent texture, not a backdrop or replace-the-canvas image.
function projectedMaterial(original,p){
 const m=original.clone();m.name=original.name+' / experimental photographic projection';
 m.onBeforeCompile=shader=>{
  Object.assign(shader.uniforms,{bundPhoto:p.texture,bundProjector:p.matrix,bundPhotoStrength:p.strength});
  shader.vertexShader=shader.vertexShader.replace('#include <common>','#include <common>\nuniform mat4 bundProjector;\nvarying vec4 bundPhotoClip;')
      .replace('#include <project_vertex>','#include <project_vertex>\n bundPhotoClip = bundProjector * modelMatrix * vec4(transformed, 1.0);');
  shader.fragmentShader=shader.fragmentShader.replace('#include <common>','#include <common>\nuniform sampler2D bundPhoto;\nuniform float bundPhotoStrength;\nvarying vec4 bundPhotoClip;')
      .replace('#include <colorspace_fragment>',`
        if (bundPhotoClip.w > 0.001 && bundPhotoStrength > 0.001) {
          vec2 uvp = (bundPhotoClip.xy / bundPhotoClip.w) * 0.5 + 0.5;
          if (all(greaterThanEqual(uvp,vec2(0.0))) && all(lessThanEqual(uvp,vec2(1.0)))) {
            vec4 sampleColor = texture2D(bundPhoto, uvp);
            gl_FragColor.rgb = mix(gl_FragColor.rgb,sampleColor.rgb, sampleColor.a * bundPhotoStrength);
          }
        }
        #include <colorspace_fragment>`);
 };
 m.customProgramCacheKey=()=> 'bund_projected_photo_v1';
 return m;
}

export async function createPhotoProjection(cityNodes){
 const loader=new THREE.TextureLoader();
 const [east,west]=await Promise.all(['pudong','bund'].map(name=>loader.loadAsync(assetUrl('photos/'+name+'.webp'))));
 for(const tex of [east,west]){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const p={east:projector(referenceViews.pudong,east),west:projector(referenceViews.bund,west)};
 const matCache={east:new Map(),west:new Map()},box=new THREE.Box3();
 for (const root of cityNodes){
  root.updateMatrixWorld(true);
  root.traverse(mesh=>{
   if(!mesh.isMesh||Array.isArray(mesh.material))return;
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
 }};
}
