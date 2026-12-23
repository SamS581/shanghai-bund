import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {assetUrl} from './assets.js';
import {frontEdge} from './landmarks.js';
import {map} from './geography.js';
import info from '../data/reconstruction/hsbc-lion.json' with {type:'json'};
export {info as lionInfo};
export async function capturedLion({shaded=false}={}){
 const response=await fetch(assetUrl('models/hsbc-lion.glb.gz'));if(!response.ok)throw Error('Lion model unavailable');
 const bytes=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();const gltf=await new GLTFLoader().parseAsync(bytes,'');
 gltf.scene.traverse(o=>{if(o.isMesh){const map=o.material.map??null;const vertexColors=!!o.geometry.attributes.color;o.material=shaded?new THREE.MeshStandardMaterial({map,vertexColors,roughness:.64,metalness:.35,side:THREE.DoubleSide}):new THREE.MeshBasicMaterial({map,vertexColors,toneMapped:false,side:THREE.DoubleSide});o.castShadow=true;o.receiveShadow=true;}});
 return gltf.scene;
}
export async function addMappedLion(scene,night=false){
 const b=map.west.find(b=>b.id==='178407325'),e=frontEdge(b.ring);
 const g=new THREE.Group();g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 // Historic entrance has a pair of lions. Only the roaring northern
 // replica is reconstructed here; the other is not cloned or implied.
 const local=new THREE.Vector3(4.1,.82,-10.3);
 const stone=await new THREE.TextureLoader().loadAsync(assetUrl('materials/hsbc-lion-plinth.webp'));stone.colorSpace=THREE.SRGBColorSpace;stone.wrapS=stone.wrapT=THREE.RepeatWrapping;stone.repeat.set(1,1);
 const pedestal=new THREE.Mesh(new THREE.BoxGeometry(1.45,.82,2.5),new THREE.MeshStandardMaterial({map:stone,color:0xc2bbb0,roughness:.92}));
 pedestal.position.set(local.x,.41,local.z);pedestal.castShadow=true;pedestal.receiveShadow=true;g.add(pedestal);
 const model=await capturedLion({shaded:night});model.rotation.y=Math.PI/2;model.position.copy(local);g.add(model);
 g.updateMatrixWorld(true);const location=g.localToWorld(local.clone());
 return {location,triangles:info.hull_triangles,observed:info.observed_vertex_fraction,group:g};
}
