// Photo-triangulated tower / known approximate lattice. No inferred daylight
// or night appearance silently substituted: the structural pilot is dusk-only.
import * as THREE from 'three';
export async function createPearlLandmark({scene,origin,read,meta}){
 const bytes=await (await read(meta.file)).arrayBuffer(),d=new DataView(bytes),n=d.getUint32(0,true),i=d.getUint32(4,true);
 if(!n||!i||i%3||8+24*n+4*i!==bytes.byteLength)throw Error('Invalid landmark mesh');
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(bytes,8,3*n),3));g.setAttribute('color',new THREE.BufferAttribute(new Float32Array(bytes,8+12*n,3*n),3));g.setIndex(new THREE.BufferAttribute(new Uint32Array(bytes,8+24*n,i),1));g.computeBoundingSphere();
 const material=new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,toneMapped:false});
 const mesh=new THREE.Mesh(g,material);mesh.position.copy(origin).multiplyScalar(-1);mesh.renderOrder=-7;scene.add(mesh);
 let enabled=meta.default===true,mode='dusk';const sync=()=>mesh.visible=enabled&&mode===meta.mode;sync();
 return {setMode(v){mode=v;sync()},setEnabled(v){enabled=!!v;sync()},stats:()=>({visible:mesh.visible,vertices:n,triangles:i/3}),dispose(){scene.remove(mesh);g.dispose();material.dispose()}};
}
