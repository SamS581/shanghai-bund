import * as THREE from 'three';
import {assetUrl} from './assets.js';
import data from '../data/reconstruction/promenade-ground-tiles.json' with {type:'json'};
// Calibrated photo appearance, bounded by manually selected static masks.
// Since camera ground elevation and map alignment are approximate, this is
// an optional local capture diagnostic, not the default surveyed surface.
export async function buildPromenadeGround(scene){
 const l=new THREE.TextureLoader(),textures=await Promise.all(data.tiles.map(t=>l.loadAsync(assetUrl('promenade/'+t.file))));
 for(let i=0;i<data.tiles.length;i++){
  const t=data.tiles[i],map=textures[i];map.colorSpace=THREE.SRGBColorSpace;map.anisotropy=8;
  const m=new THREE.MeshStandardMaterial({map,roughness:.93,transparent:true,alphaTest:.035,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-2});
  const o=new THREE.Mesh(new THREE.PlaneGeometry(t.size,t.size),m);o.rotation.x=-Math.PI/2;o.position.set(t.x+t.size/2,.015,t.z+t.size/2);o.receiveShadow=true;scene.add(o);
 }
 return {tiles:data.tiles.length,areaM2:data.totalAreaM2};
}
