import * as THREE from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {assetUrl} from './assets.js';
import {frontEdge} from './landmarks.js';
import {map} from './geography.js';
import info from '../data/reconstruction/hsbc-lion.json' with {type:'json'};
import southInfo from '../data/reconstruction/hsbc-lion-south.json' with {type:'json'};
export {info as lionInfo,southInfo as southLionInfo};
export async function capturedLion({shaded=false,south=false}={}){
 const response=await fetch(assetUrl(south?'models/hsbc-lion-south.glb.gz':'models/hsbc-lion.glb.gz'));if(!response.ok)throw Error('Lion model unavailable');
 const bytes=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();const gltf=await new GLTFLoader().parseAsync(bytes,'');
 gltf.scene.traverse(o=>{if(o.isMesh){const map=o.material.map??null;const vertexColors=!!o.geometry.attributes.color;o.material=shaded?new THREE.MeshStandardMaterial({map,vertexColors,roughness:.64,metalness:.35,side:THREE.DoubleSide}):new THREE.MeshBasicMaterial({map,vertexColors,toneMapped:false,side:THREE.DoubleSide});o.castShadow=true;o.receiveShadow=true;}});
 return gltf.scene;
}
export async function addMappedLion(scene,night=false){
 const b=map.west.find(b=>b.id==='178407325'),e=frontEdge(b.ring);
 const g=new THREE.Group();g.position.set(e.x,0,e.z);g.rotation.y=e.angle;scene.add(g);
 // The two sculptures are individually reconstructed from their own
 // video sequences. Their scale and relative placement are approximate.
 const local=new THREE.Vector3(4.1,.82,-10.3);
 const stone=await new THREE.TextureLoader().loadAsync(assetUrl('materials/hsbc-lion-plinth.webp'));stone.colorSpace=THREE.SRGBColorSpace;stone.wrapS=stone.wrapT=THREE.RepeatWrapping;stone.repeat.set(1,1);
 const pedestal=new THREE.Mesh(new THREE.BoxGeometry(1.45,.82,2.5),new THREE.MeshStandardMaterial({map:stone,color:0xc2bbb0,roughness:.92}));
 pedestal.position.set(local.x,.41,local.z);pedestal.castShadow=true;pedestal.receiveShadow=true;g.add(pedestal);
 const model=await capturedLion({shaded:night});model.rotation.y=Math.PI/2;model.position.copy(local);g.add(model);
 const localSouth=new THREE.Vector3(4.1,.82,10.3);const pedestalSouth=pedestal.clone();pedestalSouth.position.set(localSouth.x,.41,localSouth.z);g.add(pedestalSouth);
 const modelSouth=await capturedLion({shaded:night,south:true});modelSouth.rotation.y=Math.PI/2;modelSouth.position.copy(localSouth);g.add(modelSouth);
 g.updateMatrixWorld(true);const location=g.localToWorld(local.clone()),southLocation=g.localToWorld(localSouth.clone());
 return {location,southLocation,triangles:info.hull_triangles,southTriangles:southInfo.hull_triangles,observed:info.observed_vertex_fraction,group:g};
}
