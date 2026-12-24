// Actual licensed facade photographs from the existing mapped Bund scene,
// placed on training-stereo aligned estimated world planes. Day and night only.
import * as THREE from 'three';
export class HistoricTimeFacades{
 constructor({scene,meta,origin,read}){Object.assign(this,{scene,meta,origin:origin.clone(),read});this.group=new THREE.Group();this.scene.add(this.group);this.group.position.copy(origin).multiplyScalar(-1);this.mode='dusk';this.enabled=meta.default===true;this.last=0;this.textures=new Map();this.rows=[]}
 async texture(name){if(this.textures.has(name))return this.textures.get(name);const bm=await createImageBitmap(await this.read(name),{imageOrientation:'flipY',premultiplyAlpha:'none',colorSpaceConversion:'none'});const t=new THREE.Texture(bm);t.colorSpace=THREE.NoColorSpace;t.flipY=false;t.generateMipmaps=true;t.minFilter=THREE.LinearMipmapLinearFilter;t.magFilter=THREE.LinearFilter;t.needsUpdate=true;t.userData.bitmap=bm;this.textures.set(name,t);return t}
 async setMode(mode){this.mode=mode;const generation=++this.last;this.clearMeshes();if(!this.enabled||mode==='dusk')return;
 const rows=await Promise.all(this.meta.rows.map(async q=>{const file=mode==='day'?q.photoDay:q.photoNight;if(!file)return null;const t=await this.texture(file);if(this.last!==generation)return null;const [x,z]=q.frontXZ,[tx,tz]=q.tangentXZ,[nx,nz]=q.eastNormalXZ,w=q.widthM,h=q.modeledFacadeHeightM,b=q.baseY+(q.photoBaseHeightM??0),offset=.45;const a=[x-tx*w/2+nx*offset,z-tz*w/2+nz*offset],c=[x+tx*w/2+nx*offset,z+tz*w/2+nz*offset];const P=[c[0],b,c[1],a[0],b,a[1],c[0],q.baseY+h,c[1],a[0],q.baseY+h,a[1]];const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(P,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute([0,0,1,0,0,1,1,1],2));geo.setIndex([0,1,2,1,3,2]);const mat=new THREE.MeshBasicMaterial({map:t,side:THREE.DoubleSide,alphaTest:.55,depthWrite:true,depthTest:true,toneMapped:false});const mesh=new THREE.Mesh(geo,mat);mesh.renderOrder=-4;this.group.add(mesh);return {mesh,id:q.id}}));if(this.last===generation)this.rows=rows.filter(Boolean);
 }
 async setEnabled(v){this.enabled=!!v;await this.setMode(this.mode)}
 clearMeshes(){for(const o of this.rows){this.group.remove(o.mesh);o.mesh.geometry.dispose();o.mesh.material.dispose()}this.rows=[]}
 stats(){return {enabled:this.enabled,mode:this.mode,facades:this.rows.length,ids:this.rows.map(r=>r.id)}}
 dispose(){this.last++;this.clearMeshes();this.scene.remove(this.group);for(const t of this.textures.values()){t.dispose();t.userData.bitmap?.close()}this.textures.clear()}
}
