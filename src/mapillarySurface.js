import * as THREE from 'three';
import data from '../data/reconstruction/mapillary-2026-dense.json' with {type:'json'};
import {assetUrl} from './assets.js';
export const mapillaryCapture=data;
export async function buildMapillarySurfaces(scene){
 const loader=new THREE.TextureLoader(), meshes=[], counts=[];
 for(let i=0;i<data.views.length;i++){
  const v=data.views[i],[w,h]=v.grid,[left,top]=v.crop;
  const [rgb,depth]=await Promise.all(['color','depth'].map(k=>loader.loadAsync(assetUrl('mapillary2026/view-'+i+'-'+k+'.webp'))));
  rgb.colorSpace=THREE.SRGBColorSpace;rgb.anisotropy=8;
  const canvas=document.createElement('canvas');canvas.width=w;canvas.height=h;
  const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(depth.image,0,0);
  const raw=ctx.getImageData(0,0,w,h).data, P=[],UV=[],D=[],OK=[],F=[],R=v.pose.rotationCameraToWorld,C=v.pose.cameraLocalM;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
   const k=y*w+x,p=k*4,d=(raw[p]*256+raw[p+1])/100;
   const az=(left+2*x)/2048*Math.PI*2,el=(.5-(top+2*y)/1024)*Math.PI;
   const q=[Math.cos(el)*Math.sin(az),Math.sin(el),-Math.cos(el)*Math.cos(az)];
   P.push(...R.map((r,j)=>C[j]+d*r.reduce((s,n,k)=>s+n*q[k],0)));
   UV.push((x+.25)/w,1-(y+.25)/h);D.push(d);OK.push(raw[p+2]>127);
  }
  function tri(a,b,c){const lo=Math.min(D[a],D[b],D[c]),hi=Math.max(D[a],D[b],D[c]);if(OK[a]&&OK[b]&&OK[c]&&hi-lo<Math.max(3,.07*lo))F.push(a,b,c);}
  for(let y=0;y<h-1;y++)for(let x=0;x<w-1;x++){
   const a=y*w+x,b=a+1,c=a+w,d=c+1;tri(a,c,b);tri(b,c,d);
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(F);g.computeBoundingSphere();
  const m=new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:rgb,side:THREE.DoubleSide,toneMapped:false}));scene.add(m);meshes.push(m);counts.push(F.length/3);
 }
 return {meshes,counts,show:(view,all=false)=>meshes.forEach((m,i)=>m.visible=all||i===view)};
}
