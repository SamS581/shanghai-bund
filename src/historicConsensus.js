// World-anchored local relief and photographic texture derived from multiple
// training panoramas. Unknown alpha remains empty. Only independently registered real day/night
// photos are shown in alternate lighting.
import * as THREE from 'three';
import {readTexture} from './routeEnvironment.js';
export class HistoricConsensus {
 constructor({scene,meta,origin,read}) {
  Object.assign(this,{scene,meta,origin:origin.clone(),read});
  this.group=new THREE.Group();this.group.position.copy(origin).multiplyScalar(-1);scene.add(this.group);
  this.enabled=meta.default===true;this.mode='dusk';this.rows=[];this.group.visible=false;this.generation=0;
 }
 async prepare(){
  const gen=++this.generation;
  const entries=await Promise.all(this.meta.rows.map(async q=>{
   const [b,t,day,night]=await Promise.all([(await this.read(q.mesh)).arrayBuffer(),readTexture(this.read,q.texture),q.dayTexture?readTexture(this.read,q.dayTexture):null,q.nightTexture?readTexture(this.read,q.nightTexture):null]);
   const d=new DataView(b),n=d.getUint32(0,true),ni=d.getUint32(4,true);
   if(n<4||ni<6||8+n*20+ni*4!==b.byteLength)throw Error('Invalid facade consensus mesh '+q.id);
   const g=new THREE.BufferGeometry();
   g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(b,8,n*3),3));
   g.setAttribute('uv',new THREE.BufferAttribute(new Float32Array(b,8+n*12,n*2),2));
   g.setIndex(new THREE.BufferAttribute(new Uint32Array(b,8+n*20,ni),1));
   const m=new THREE.MeshBasicMaterial({map:t,alphaTest:.72,depthWrite:true,depthTest:true,side:THREE.DoubleSide,toneMapped:false});
   const mesh=new THREE.Mesh(g,m);mesh.renderOrder=-6;return {mesh,t,day,night,id:q.id};
  }));
  if(gen!==this.generation){for(const e of entries){e.mesh.geometry.dispose();e.mesh.material.dispose();for(const t of [e.t,e.day,e.night].filter(Boolean)){t.dispose();t.userData.bitmap?.close()}}return;}
  this.rows=entries;entries.forEach(e=>this.group.add(e.mesh));this.sync();
 }
 sync(){this.group.visible=this.enabled&&this.rows.length>0;for(const e of this.rows){const tex=this.mode==='day'?e.day:this.mode==='night'?e.night:e.t;e.mesh.visible=!!tex;if(tex&&e.mesh.material.map!==tex){e.mesh.material.map=tex;e.mesh.material.needsUpdate=true}}}
 setMode(v){this.mode=v;this.sync()}
 setEnabled(v){this.enabled=!!v;this.sync()}
 stats(){return {enabled:this.enabled,visible:this.group.visible&&this.rows.some(e=>e.mesh.visible),facades:this.rows.length,visibleFacades:this.group.visible?this.rows.filter(e=>e.mesh.visible).length:0,triangles:this.rows.reduce((s,e)=>s+(this.group.visible&&e.mesh.visible?e.mesh.geometry.index.count/3:0),0)}}
 dispose(){this.generation++;this.scene.remove(this.group);for(const e of this.rows){e.mesh.geometry.dispose();e.mesh.material.dispose();for(const t of [e.t,e.day,e.night].filter(Boolean)){t.dispose();t.userData.bitmap?.close()}}this.rows=[]}
}
