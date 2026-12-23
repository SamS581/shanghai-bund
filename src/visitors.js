import * as THREE from 'three';
import {shoreline,walkLimits} from './geography.js';
import {assetUrl} from './assets.js';
import visitorPhotos from '../data/visitor-photo-manifest.json' with {type:'json'};

const models=['human.glb','person.glb','chinese-woman.glb','asian-man.glb'];
let seed=9017;
function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;}
// Synthetic, stationary visitors at the rail edge, not tracked people or a crowd simulation.
// Keep the unobstructed walk corridor intact: figures remain outside walkLimits.
export async function createVisitors(scene,quality,enabled=true,photoCrowd=false,heightAt=()=>0){
 if(!enabled)return {count:0};
 const {GLTFLoader}=await import('three/addons/loaders/GLTFLoader.js');
 const loader=new GLTFLoader();
 const imported=await Promise.all(models.map(name=>loader.loadAsync(assetUrl('models/'+name))));
 const geometry=imported.map(g=>{
  g.scene.updateMatrixWorld(true);let found=null;g.scene.traverse(o=>{if(o.isMesh&&!found)found=o;});
  if(!found||Array.isArray(found.material))throw new Error('Unexpected visitor asset');
  const geom=found.geometry.clone().applyMatrix4(found.matrixWorld);
  geom.computeBoundingBox();const b=geom.boundingBox,center=b.getCenter(new THREE.Vector3()),height=b.max.y-b.min.y;
  geom.translate(-center.x,-b.min.y,-center.z);geom.scale(1/height,1/height,1/height);geom.computeBoundingSphere();
  return {geom,mat:found.material};
 });
 const instances=[];let j=0;
 for(let z=-360;z<=360;z+=quality==='low'?16:11){
  const loc=z+(rand()-.5)*6,groupCount=rand()>.45?2:1;
  for(let i=0;i<groupCount;i++){
   const zi=loc+i*1.2,wx=shoreline(zi)[0],x=wx-1.32;
   instances.push({model:j++%models.length,x,z:zi,yaw:Math.PI/2+(rand()-.5)*1.25,height:1.57+rand()*.24});
  }
  if(quality!=='low'&&rand()>.65){let zi=loc+4;instances.push({model:j++%models.length,x:walkLimits(zi).minX-.65,z:zi,yaw:(rand()-.5)*Math.PI,height:1.60+rand()*.20});}
 }
 const spriteMaterials=photoCrowd?await Promise.all(visitorPhotos.files.map(async row=>{const tex=await new THREE.TextureLoader().loadAsync(assetUrl('models/'+row.file));tex.colorSpace=THREE.SRGBColorSpace;return {mat:new THREE.SpriteMaterial({map:tex,transparent:true,alphaTest:.25,toneMapped:false,depthWrite:true}),aspect:row.aspect};})):[];
 const lod=[];const zero=new THREE.Matrix4().makeScale(0,0,0);
 for(let k=0;k<geometry.length;k++){
  const chunks=new Map();
  for(const p of instances.filter(p=>p.model===k)){const key=Math.floor(p.z/55);if(!chunks.has(key))chunks.set(key,[]);chunks.get(key).push(p);}
  for(const chunk of chunks.values()){
   const mesh=new THREE.InstancedMesh(geometry[k].geom,geometry[k].mat,chunk.length),o=new THREE.Object3D();
   chunk.forEach((p,i)=>{o.position.set(p.x,heightAt(p.x,p.z),p.z);o.rotation.y=p.yaw;o.scale.setScalar(p.height);o.updateMatrix();mesh.setMatrixAt(i,o.matrix);
    if(spriteMaterials.length){const info=spriteMaterials[(k+i)%spriteMaterials.length],sprite=new THREE.Sprite(info.mat);sprite.center.set(.5,0);sprite.position.set(p.x,.02+heightAt(p.x,p.z),p.z);sprite.scale.set(p.height*info.aspect,p.height,1);sprite.visible=false;scene.add(sprite);lod.push({sprite,mesh,index:i,matrix:o.matrix.clone(),far:false});}
   });
   mesh.computeBoundingSphere();mesh.castShadow=true;mesh.receiveShadow=true;scene.add(mesh);
  }
 }
 return {count:instances.length,photoCount:lod.length,update(camera){for(const p of lod){const dist=camera.position.distanceTo(p.sprite.position);const far=p.far?dist>11.5:dist>14;if(far===p.far)continue;p.far=far;p.sprite.visible=far;p.mesh.setMatrixAt(p.index,far?zero:p.matrix);p.mesh.instanceMatrix.needsUpdate=true;}}};
}
