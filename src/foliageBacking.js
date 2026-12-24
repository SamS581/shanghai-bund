// Measured multi-camera voxel-supported foliage interior.
// This is a static backing for holes in the photographic reconstruction,
// not an independently surveyed canopy surface.
import * as THREE from 'three';
export async function createFoliageBacking({scene,origin,read,meta}){
 const bytes=await (await read(meta.file)).arrayBuffer(),d=new DataView(bytes);const n=d.getUint32(0,true),i=d.getUint32(4,true);if(8+24*n+4*i!==bytes.byteLength||!n||!i)throw Error('Invalid foliage backing mesh');
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(bytes,8,3*n),3));g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(bytes,8+12*n,3*n),3));g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes,8+24*n,i),1));
 const mat=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,toneMapped:false,color:0xffffff});if(meta.depthBias){mat.onBeforeCompile=shader=>{shader.uniforms.backingBias={value:meta.depthBias};shader.vertexShader='uniform float backingBias;\n'+shader.vertexShader.replace('#include <project_vertex>','#include <project_vertex>\nmvPosition.xyz*=1.+backingBias;gl_Position=projectionMatrix*mvPosition;');};mat.customProgramCacheKey=()=>String(meta.depthBias)}const mesh=new THREE.Mesh(g,mat);mesh.position.copy(origin).multiplyScalar(-1);mesh.visible=meta.default!==false;mesh.renderOrder=-6;scene.add(mesh);
 return {setMode(mode){mat.color.setRGB(mode==='day'?1.26:mode==='night'?.35:1,mode==='day'?1.35:mode==='night'?.27:1,mode==='day'?1.24:mode==='night'?.18:1)},setEnabled(v){mesh.visible=!!v},stats:()=>({visible:mesh.visible,vertices:n,triangles:i/3}),dispose(){scene.remove(mesh);g.dispose();mat.dispose()}};
}
