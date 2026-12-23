import {assetUrl} from './assets.js';
import * as THREE from 'three';

export async function pbrMaterial(asset,{color=0xffffff,normalStrength=1,roughness=1}={}){
 const loader=new THREE.TextureLoader();
 const maps=await Promise.all(['color','normal','roughness'].map(kind=>loader.loadAsync(assetUrl('materials/'+asset+'_'+kind+'.webp'))));
 maps.forEach((t,i)=>{t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;if(i===0)t.colorSpace=THREE.SRGBColorSpace;});
 return new THREE.MeshStandardMaterial({color,map:maps[0],normalMap:maps[1],roughnessMap:maps[2],normalScale:new THREE.Vector2(normalStrength,normalStrength),roughness,metalness:0});
}
