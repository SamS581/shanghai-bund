// Opaque independently observed pavement tiles. Shared fitted terrain in
// geographic coordinates; each texture occupies its exclusive half-open Z band.
import * as THREE from 'three';
import {applyGroundLampLight} from './groundLampLight.js';
function terrainY(x,z,meta){
 let [a,b,c]=meta.planeYXZ,y=a*x+b*z+c;
 for(const band of meta.planeBands??[]){const [a,b,c]=band.planeYXZ,[lo,hi]=band.blendZ,t=THREE.MathUtils.smoothstep(z,lo,hi);y=THREE.MathUtils.lerp(y,a*x+b*z+c,t)}
 return y;
}
export class GroundTileStream{
 constructor({scene,meta,read,origin,maxNear=4,onChange=()=>{},coherentMeta=null,stoneTexture=null,grainTexture=null,clipEdge=null}){
  this.scene=scene;this.clipEdge=clipEdge;this.meta=meta;this.read=read;this.origin=origin.clone();this.maxNear=maxNear;this.onChange=onChange;this.loaded=new Map();this.pending=new Map();this.wanted=new Set();this.visible=true;this.tint=new THREE.Color(1,1,1);this.lampFit=null;this.coherentMeta=coherentMeta;this.stoneTexture=stoneTexture;this.grainTexture=grainTexture;this.coherent=!!coherentMeta?.default;this.coherentTiles=new Map((coherentMeta?.tiles??[]).map(t=>[t.tile,t]));this.groundMode='dusk';
  this.tiles=[...(meta.tiles??[{tile:'pilot',file:'ground-native.png',boundsXZ:meta.boundsXZ,dimensions:meta.dimensions}])].sort((a,b)=>a.boundsXZ[1]-b.boundsXZ[1]);
  if(!this.tiles.length)throw Error('No pavement tiles');
  for(const tile of this.tiles){const [x0,z0,x1,z1]=tile.boundsXZ;if(![x0,z0,x1,z1].every(Number.isFinite)||x1<=x0||z1<=z0)throw Error('Invalid observed pavement bounds')}
  for(let i=1;i<this.tiles.length;i++)if(this.tiles[i-1].boundsXZ[3]>this.tiles[i].boundsXZ[1]+1e-5)throw Error('Overlapping pavement ownership');
 }
 pick(z){const d=t=>Math.max(t.boundsXZ[1]-z,z-t.boundsXZ[3],0);return this.tiles.slice().sort((a,b)=>d(a)-d(b)).slice(0,this.maxNear);}
 async update(z){
  const chosen=this.pick(z),sig=chosen.map(t=>t.tile).sort().join('|');if(sig===this.sig)return;
  this.sig=sig;this.wanted=new Set(chosen.map(t=>t.tile));
  for(const [id,m] of this.loaded)if(!this.wanted.has(id)){this.remove(m);this.loaded.delete(id)}
  try{await Promise.all(chosen.map(t=>this.load(t)));this.onChange(this.stats())}catch(e){this.sig=null;throw e;}
 }
 async load(t){
  if(this.loaded.has(t.tile))return;if(this.pending.has(t.tile))return this.pending.get(t.tile);
  const job=(async()=>{
   const ct=this.coherent?this.coherentTiles.get(t.tile):null;const bitmap=await createImageBitmap(await this.read((this.groundMode==='day'?ct?.dayFile:null)??ct?.file??t.file),{imageOrientation:'flipY'});
   if(!this.wanted.has(t.tile)){bitmap.close();return}
   if(bitmap.width!==t.dimensions[0]||bitmap.height!==t.dimensions[1]){bitmap.close();throw Error('Pavement dimensions mismatch')}
   const tex=new THREE.Texture(bitmap);tex.colorSpace=THREE.NoColorSpace;tex.minFilter=THREE.LinearMipmapLinearFilter;tex.magFilter=THREE.LinearFilter;tex.needsUpdate=true;
   const [x0,z0,x1,z1]=t.boundsXZ,nx=Math.max(1,Math.ceil((x1-x0)/.5)),nz=Math.max(1,Math.ceil((z1-z0)/.5));
   const positions=[],uv=[],ind=[];
   for(let j=0;j<=nz;j++)for(let i=0;i<=nx;i++){const v=j/nz,z=THREE.MathUtils.lerp(z0,z1,v),bound=this.clipEdge?Math.max(x0,this.clipEdge(z,x1)):x1,x=THREE.MathUtils.lerp(x0,bound,i/nx),u=(x-x0)/(x1-x0);positions.push(x,terrainY(x,z,this.meta)+.002,z);uv.push(u,1-v)}
   for(let j=0;j<nz;j++)for(let i=0;i<nx;i++){const a=j*(nx+1)+i,b=a+1,c=a+nx+1,d=c+1;ind.push(a,c,b,b,c,d)}
   const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(ind);
   applyGroundLampLight(geo,new THREE.Vector3(),this.lampFit);
   const mesh=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({map:tex,vertexColors:true,alphaTest:.995,side:THREE.DoubleSide,depthWrite:true,depthTest:true,toneMapped:false}));
   if(ct&&this.stoneTexture){
    const angle=(ct.stoneAngleDeg??0)*Math.PI/180,cs=Math.cos(angle),sn=Math.sin(angle),stone=this.stoneTexture;
    mesh.material.onBeforeCompile=shader=>{
     shader.uniforms.stoneMap={value:stone};shader.uniforms.stoneAxis={value:new THREE.Vector2(cs,sn)};if(this.grainTexture){shader.uniforms.grainMap={value:this.grainTexture};shader.uniforms.grainScale={value:this.coherentMeta.grainScaleM??.60};shader.uniforms.grainStrength={value:this.coherentMeta.grainStrength??1.5}}
     shader.vertexShader='varying vec2 vStoneXY;\n'+shader.vertexShader.replace('#include <begin_vertex>','#include <begin_vertex>\n vStoneXY=position.xz;');
     shader.fragmentShader='varying vec2 vStoneXY; uniform sampler2D stoneMap; uniform vec2 stoneAxis;\n'+shader.fragmentShader.replace('#include <map_fragment>','#include <map_fragment>\n vec2 slab=vec2(dot(vStoneXY,stoneAxis),dot(vStoneXY,vec2(-stoneAxis.y,stoneAxis.x)))/1.30; vec3 grain=texture2D(stoneMap,slab).rgb; float stoneLum=dot(grain,vec3(0.333333)); diffuseColor.rgb*=clamp(stoneLum/0.53,0.70,1.16);');
     if(this.grainTexture){shader.fragmentShader='uniform sampler2D grainMap; uniform float grainScale,grainStrength;\n'+shader.fragmentShader.replace('diffuseColor.rgb*=clamp(stoneLum/0.53,0.70,1.16);','diffuseColor.rgb*=clamp(stoneLum/0.53,0.70,1.16); vec2 g=vStoneXY/grainScale; float fineGrain=texture2D(grainMap,g).r-.5; diffuseColor.rgb*=clamp(1.+fineGrain*grainStrength,.72,1.28);');}
    };mesh.material.customProgramCacheKey=()=> this.grainTexture?'coherent-granite-actual-v2':'coherent-granite-v1';
   }
   mesh.material.color.copy(this.lampFit?new THREE.Color(1,1,1):this.tint);mesh.position.copy(this.origin).multiplyScalar(-1);mesh.renderOrder=-10;mesh.visible=this.visible;mesh.userData.bitmap=bitmap;
   this.scene.add(mesh);this.loaded.set(t.tile,mesh);
  })().finally(()=>this.pending.delete(t.tile));this.pending.set(t.tile,job);return job
 }
 setOrigin(o){this.origin.copy(o);for(const m of this.loaded.values())m.position.copy(o).multiplyScalar(-1)}
 setTint(t,fit=null){this.tint.setRGB(...(t??[1,1,1]));this.lampFit=fit;for(const m of this.loaded.values()){applyGroundLampLight(m.geometry,new THREE.Vector3(),fit);m.material.color.copy(fit?new THREE.Color(1,1,1):this.tint)}}
 async setGroundMode(mode,z){const changed=(this.groundMode==='day')!==(mode==='day');this.groundMode=mode;if(!changed||!this.coherent)return;await Promise.allSettled([...this.pending.values()]);for(const [id,m] of this.loaded)if(this.coherentTiles.get(id)?.dayFile){this.remove(m);this.loaded.delete(id)}this.sig=null;await this.update(z)}
 async setCoherent(v,z){const q=!!v&&!!this.coherentMeta;if(q===this.coherent)return;this.coherent=q;await Promise.allSettled([...this.pending.values()]);for(const m of this.loaded.values())this.remove(m);this.loaded.clear();this.sig=null;await this.update(z)}
 setVisible(v){this.visible=v;for(const m of this.loaded.values())m.visible=v}
 remove(m){this.scene.remove(m);m.geometry.dispose();m.material.map.dispose();m.material.dispose();m.userData.bitmap?.close()}
 stats(){return {ids:[...this.loaded.keys()].sort(),resident:this.loaded.size,pending:this.pending.size,coherent:this.coherent}}
 dispose(){this.wanted.clear();for(const m of this.loaded.values())this.remove(m);this.loaded.clear();this.stoneTexture?.dispose();this.stoneTexture?.userData.bitmap?.close();this.grainTexture?.dispose();this.grainTexture?.userData.bitmap?.close()}
}
