// Local owner-authorized daylight architectural textures on captured 3D depth.
// The original photographs stay private; only masked color derivatives are
// packaged in the owner's preview. No source image is read from the network.
import * as THREE from 'three';
export class OwnerWestDay {
 constructor({scene,origin,meta,read}){Object.assign(this,{scene,origin:origin.clone(),meta,read});this.group=new THREE.Group();this.group.position.copy(origin).multiplyScalar(-1).add(new THREE.Vector3(...meta.origin));this.group.visible=false;scene.add(this.group);this.mode='dusk';this.enabled=meta.default===true;this.cache=new Map();this.pending=new Map();this.epoch=0;this.active=[];this.signature='';}
 async get(q){if(this.cache.has(q.id))return this.cache.get(q.id);if(this.pending.has(q.id))return this.pending.get(q.id);const job=(async()=>{const [buf,bm]=await Promise.all([(await this.read(q.meshFile)).arrayBuffer(),(async()=>createImageBitmap(await this.read(q.colorFile),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'}))()]);if(this.disposed){bm.close();return null}
 const d=new DataView(buf),n=d.getUint32(0,true),ni=d.getUint32(4,true);if(n<3||ni<3||8+20*n+4*ni!==buf.byteLength){bm.close();throw Error('Invalid local day facade mesh')}
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.BufferAttribute(new Float32Array(buf,8,n*3),3));geo.setAttribute('uv',new THREE.BufferAttribute(new Float32Array(buf,8+n*12,n*2),2));geo.setIndex(new THREE.BufferAttribute(new Uint32Array(buf,8+20*n,ni),1));const tex=new THREE.Texture(bm);tex.colorSpace=THREE.NoColorSpace;tex.flipY=false;tex.minFilter=THREE.LinearMipmapLinearFilter;tex.magFilter=THREE.LinearFilter;tex.needsUpdate=true;tex.userData.bitmap=bm;
 const material=new THREE.MeshBasicMaterial({map:tex,alphaTest:.6,depthWrite:true,depthTest:true,toneMapped:false,side:THREE.DoubleSide,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1});const mesh=new THREE.Mesh(geo,material);mesh.renderOrder=-2;mesh.visible=false;mesh.frustumCulled=false;this.group.add(mesh);const o={mesh,geo,material,tex};this.cache.set(q.id,o);return o;})().finally(()=>this.pending.delete(q.id));this.pending.set(q.id,job);return job;
 }
 setMode(mode){this.mode=mode;this.group.visible=this.enabled&&mode==='day';}
 setEnabled(v){this.enabled=!!v;this.group.visible=this.enabled&&this.mode==='day';}
 async update(camera){if(this.disposed)return;this.group.visible=this.enabled&&this.mode==='day';if(!this.group.visible)return;
 const p=camera.position.clone().add(this.origin),dist=q=>p.distanceTo(new THREE.Vector3(...q.cameraWorldM));const selected=this.meta.rows.filter(q=>dist(q)<(this.meta.maxSourceDistanceM??25)).sort((a,b)=>dist(a)-dist(b)).slice(0,2),sig=selected.map(q=>q.id).join('|');if(sig===this.signature)return;this.signature=sig;const epoch=++this.epoch;
 try{const objects=await Promise.all(selected.map(q=>this.get(q)));if(this.disposed||epoch!==this.epoch)return;this.active=selected.map(q=>q.id);const want=new Set(this.active);for(const [id,o] of this.cache){if(want.has(id))o.mesh.visible=true;else{this.drop(o);this.cache.delete(id)}}}catch(e){if(epoch===this.epoch)this.signature='';throw e}}
 drop(o){this.group.remove(o.mesh);o.geo.dispose();o.material.dispose();o.tex.dispose();o.tex.userData.bitmap?.close();}
 stats(){return {enabled:this.enabled,mode:this.mode,visible:this.group.visible,resident:this.cache.size,active:this.active,triangles:[...this.cache.values()].filter(o=>o.mesh.visible).reduce((s,o)=>s+o.geo.index.count/3,0),pending:this.pending.size}}
 dispose(){this.disposed=true;this.epoch++;this.scene.remove(this.group);for(const o of this.cache.values())this.drop(o);this.cache.clear()}
}
