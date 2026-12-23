import * as THREE from 'three';
import {assetUrl} from './assets.js';
import data from '../data/reconstruction/customs-walk-dense.json' with {type:'json'};
export {data as videoWalkData};
export async function buildVideoWalkGeometry(scene,raw=false){
 const loader=new THREE.TextureLoader(),meshes=[],counts=[];
 for(const v of data.views){
  const tex=await loader.loadAsync(assetUrl('video/'+v.texture));tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
  const bytes=Uint8Array.from(atob(raw?v.positionsRawGzipCM:v.positionsGzipCM),c=>c.charCodeAt(0));
  const decoded=await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const buf=new DataView(decoded),pos=[],uv=[],valid=[],indices=[];
  for(let y=0;y<v.height;y++)for(let x=0;x<v.width;x++){
   const i=y*v.width+x,d=[0,1,2].map(k=>buf.getInt16(i*6+k*2,true));const ok=d[0]!==-32768;
   valid.push(ok);pos.push(...d.map((val,k)=>ok?data.datum[k]+val*.01:0));
   uv.push((v.sample0[0]+x*v.stride+.5)/v.sourceSize[0],1-(v.sample0[1]+y*v.stride+.5)/v.sourceSize[1]);
  }
  const edge=(a,b)=>Math.hypot(pos[a*3]-pos[b*3],pos[a*3+1]-pos[b*3+1],pos[a*3+2]-pos[b*3+2]);
  function tri(a,b,c){
   if(!valid[a]||!valid[b]||!valid[c])return;
   if(Math.max(edge(a,b),edge(b,c),edge(c,a))<(raw?1.15:2.7))indices.push(a,b,c);
  }
  for(let y=0;y<v.height-1;y++)for(let x=0;x<v.width-1;x++){const a=y*v.width+x,b=a+1,c=a+v.width,d=c+1;tri(a,c,b);tri(b,c,d);}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(indices);g.computeBoundingSphere();
  const mesh=new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:tex,toneMapped:false,side:THREE.DoubleSide,alphaTest:.35}));mesh.name='video stereo frame '+v.frame;scene.add(mesh);meshes.push(mesh);counts.push(indices.length/3);
 }
 return {meshes,counts,triangles:counts.reduce((a,b)=>a+b,0)};
}
