// One SparkRenderer sorts the visible tile SplatMeshes and the shared far layer together.
// Each near tile has a half-open core in global metric Z and its own local origin.
import * as THREE from 'three';
import {SplatMesh} from '@sparkjsdev/spark';
import {filterVertexPLY} from './plyMask.js';
import {patchVertexPLYColor} from './plyColorPatch.js';
export class SplatTileStream {
 constructor({scene,manifest,read,maxNear=3,onChange=()=>{}}){
  this.scene=scene;this.meta=manifest;this.read=read;this.maxNear=maxNear;this.onChange=onChange;
  this.origin=new THREE.Vector3(...manifest.sceneOriginM);this.loaded=new Map();this.pending=new Map();this.wanted=new Set();this.epoch=0;this.mode='dusk';this.farFile=null;this.historicOverride=false;this.nearTint=new THREE.Color(1,1,1);
  if(!Array.isArray(manifest.tiles)||!manifest.tiles.length)throw new Error('No tiles in manifest');
  const ids=new Set();for(const t of manifest.tiles){if(ids.has(t.id))throw new Error('Duplicate tile ID');ids.add(t.id);if(t.kind==='near'&&!(t.coreZ[1]>t.coreZ[0]))throw new Error('Invalid tile core')}
  const near=manifest.tiles.filter(t=>t.kind==='near').sort((a,b)=>a.coreZ[0]-b.coreZ[0]);
  for(let i=1;i<near.length;i++)if(near[i-1].coreZ[1]>near[i].coreZ[0]+1e-6)throw new Error('Overlapping near ownership cores');
 }
 choose(z){
  const distance=t=>z<t.coreZ[0]?t.coreZ[0]-z:z>t.coreZ[1]?z-t.coreZ[1]:0;
  const near=this.meta.tiles.filter(t=>t.kind==='near').sort((a,b)=>distance(a)-distance(b)).slice(0,this.maxNear).map(t=>this.historicOverride&&this.mode==='dusk'&&(t.historicDuskFile||t.historicDuskMask)?{...t,id:t.id+'-historic',file:t.historicDuskMask?t.file:t.historicDuskFile,keepMask:t.historicDuskMask??null,keepPoints:t.historicDuskPoints}:t.baseKeepMask?{...t,keepMask:t.baseKeepMask,keepPoints:t.baseKeptPoints}:t);
  const shared=this.meta.tiles.filter(t=>t.kind==='shared'&&(!t.lightingModes||t.lightingModes.includes(this.mode))).map(t=>t.id==='shared-far'&&this.farFile?{...t,id:'shared-far-'+this.mode,file:this.farFile,...(t.pearlModeMasks?.[this.mode]?.sourceFile===this.farFile?{keepMask:t.pearlModeMasks[this.mode].file,keepPoints:t.pearlModeMasks[this.mode].kept}: {})}:this.mode==='dusk'&&t.id==='shared-far'&&t.pearlDuskKeepMask?{...t,id:'shared-far-pearl-dusk',keepMask:t.pearlDuskKeepMask,keepPoints:t.pearlDuskKeptPoints}:t);return [...shared,...near];
 }
 async update(z){
  const selected=this.choose(z);const signature=selected.map(t=>t.id).sort().join('|');
  if(signature===this.signature)return;
  this.signature=signature;this.wanted=new Set(selected.map(t=>t.id));const epoch=++this.epoch;
  for(const [id,m] of this.loaded)if(!this.wanted.has(id)){this.scene.remove(m);m.dispose();this.loaded.delete(id)}
  try{await Promise.all(selected.map(t=>this.load(t)))}catch(e){if(epoch===this.epoch)this.signature=null;throw e}
  if(epoch===this.epoch)this.onChange(this.stats());
 }
 async load(t){
  if(this.loaded.has(t.id))return;
  if(this.pending.has(t.id))return this.pending.get(t.id);
  const job=(async()=>{
   let bytes=await this.read(t.file);if(t.keepMask){const mask=await this.read(t.keepMask);bytes=filterVertexPLY(bytes,mask,t.keepPoints??t.historicDuskPoints)}if(t.colorPatch)bytes=patchVertexPLYColor(bytes,await this.read(t.colorPatch),t.restColorScale);
   if(!this.wanted.has(t.id))return;
   const mesh=new SplatMesh({fileBytes:bytes,fileName:t.file,extSplats:true,enableLod:false});
   mesh.position.set(...t.originM).sub(this.origin);mesh.maxSh=2;mesh.userData.kind=t.kind;mesh.userData.lightingTints=t.lightingTints??null;if(t.kind==='near')mesh.recolor.copy(this.nearTint);else if(t.lightingTints?.[this.mode])mesh.recolor.setRGB(...t.lightingTints[this.mode]);
   await mesh.initialized;
   if(!this.wanted.has(t.id)){mesh.dispose();return}
   this.scene.add(mesh);this.loaded.set(t.id,mesh);
  })().finally(()=>this.pending.delete(t.id));
  this.pending.set(t.id,job);return job;
 }
 async setHistoricOverride(enabled,z){this.historicOverride=!!enabled;await this.update(z)}
 async setLighting(mode,farFile,tint,z){this.mode=mode;this.farFile=farFile??null;this.nearTint.setRGB(...(tint??[1,1,1]));for(const m of this.loaded.values()){if(m.userData.kind==='near')m.recolor.copy(this.nearTint);else if(m.userData.lightingTints)m.recolor.setRGB(...(m.userData.lightingTints[mode]??[1,1,1]))}await this.update(z)}
 stats(){let points=0;for(const mesh of this.loaded.values())points+=mesh.extSplats?.numSplats??mesh.packedSplats?.numSplats??0;return {ids:[...this.loaded.keys()].sort(),near:[...this.loaded.keys()].filter(id=>this.loaded.get(id)?.userData.kind==='near').length,points,pending:this.pending.size}}
 dispose(){this.wanted.clear();++this.epoch;for(const mesh of this.loaded.values()){this.scene.remove(mesh);mesh.dispose()}this.loaded.clear()}
}
