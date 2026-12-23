import * as THREE from 'three';
import {assetUrl} from './assets.js';
import meta from '../data/reconstruction/pudong-proxy.json' with {type:'json'};
import nightMeta from '../data/reconstruction/pudong-night-proxy.json' with {type:'json'};
// The captured rays use geographic planar distances and a ground-aligned
// vertical scale. This is a photographic proxy, not measured volumetric data.
export function proxyBearing(x,z,night=false){
 const m=night?nightMeta:meta;const a=Math.atan2(z-m.anchor[1],x-m.anchor[0])-m.heading;
 return 480+m.f*Math.tan(a);
}
export function capturedSector(x,z,night=false){
 if(x<300)return false;const m=night?nightMeta:meta;
 const a=Math.atan2(z-m.anchor[1],x-m.anchor[0])-m.heading;const [lo,hi]=m.coverage??[72,962];
 return Math.abs(a)<Math.PI/2 && proxyBearing(x,z,night)>lo && proxyBearing(x,z,night)<hi;
}
export async function buildSkylineProxy(scene){
 const [photo,depth]=await Promise.all(['pudong-proxy-photo.webp','pudong-proxy-depth.webp'].map(f=>new THREE.TextureLoader().loadAsync(assetUrl('panorama/'+f))));
 photo.colorSpace=THREE.SRGBColorSpace;photo.anisotropy=8;
 const c=document.createElement('canvas');c.width=meta.width;c.height=meta.height;
 const ctx=c.getContext('2d',{willReadFrequently:true});ctx.drawImage(depth.image,0,0);const data=ctx.getImageData(0,0,c.width,c.height).data;
 const W=480,H=214,positions=[],uv=[],indices=[],ds=[],mask=[];
 for(let j=0;j<=H;j++)for(let i=0;i<=W;i++){
  const u=i/W,v=j/H,x=Math.min(meta.width-1,Math.floor(u*meta.width)),y=Math.min(meta.height-1,Math.floor(v*meta.height));
  const k=(y*meta.width+x)*4,d=(data[k]*256+data[k+1])/65535*meta.depthMax;
  const a=Math.atan((u*meta.width-480)/meta.f)+meta.heading;
  const h=d*(meta.baseY-v*meta.height)/meta.fy;
  positions.push(meta.anchor[0]+d*Math.cos(a),h,meta.anchor[1]+d*Math.sin(a));uv.push(u,1-v);ds.push(d);mask.push(data[k+2]>0);
 }
 // The alpha mask preserves the actual silhouette. Discontinuity edges are
 // deliberately omitted rather than stretching one building along another.
 let clipped=0;
 function tri(a,b,c){
  if(!mask[a]&&!mask[b]&&!mask[c])return;
  const dd=[ds[a],ds[b],ds[c]];
  if(Math.max(...dd)/Math.max(1,Math.min(...dd))>1.6){clipped++;return;}
  indices.push(a,b,c);
 }
 for(let j=0;j<H;j++)for(let i=0;i<W;i++){const a=j*(W+1)+i,b=a+1,c=a+W+1,d=c+1;tri(a,c,b);tri(b,c,d);}
 const g=new THREE.BufferGeometry();
 g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));
 g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(indices);g.computeBoundingSphere();
 const mat=new THREE.MeshBasicMaterial({map:photo,alphaTest:.08,side:THREE.DoubleSide,toneMapped:false});
 const mesh=new THREE.Mesh(g,mat);mesh.name='Pudong: geographic photographic depth proxy';scene.add(mesh);
 return {vertices:positions.length/3,triangles:indices.length/3,clipped,proxySupport:meta.proxy_depth_support_fraction};
}

export async function buildLayeredSkyline(scene,night=false){
 const m=night?nightMeta:meta;
 const [photo,labels]=await Promise.all((night?['pudong-night-photo.webp','pudong-night-labels.webp']:['pudong-proxy-photo.webp','pudong-proxy-labels.webp']).map(f=>new THREE.TextureLoader().loadAsync(assetUrl('panorama/'+f))));
 photo.colorSpace=THREE.SRGBColorSpace;photo.anisotropy=8;
 labels.minFilter=labels.magFilter=THREE.NearestFilter;labels.generateMipmaps=false;
 const surfaces=[];
 for(const layer of m.layers){
  const [x0,y0,x1,y1]=layer.bounds;
  const bearing=Math.atan((layer.centerX-480)/m.f)+m.heading;
  const coords=[[x0,y0],[x0,y1],[x1,y0],[x1,y1]],uv=[];
  for(const [x,y] of coords)uv.push(x/m.width,1-y/m.height);
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(new Float32Array(12),3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex([0,1,2,2,1,3]);
  const mat=new THREE.MeshBasicMaterial({map:photo,alphaTest:.08,side:THREE.DoubleSide,toneMapped:false,fog:!night});
  mat.onBeforeCompile=shader=>{
   shader.uniforms.captureLabels={value:labels};shader.uniforms.captureLayer={value:layer.id};
   shader.fragmentShader=shader.fragmentShader.replace('#include <common>','#include <common>\nuniform sampler2D captureLabels;\nuniform float captureLayer;');
   shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>','#include <map_fragment>\nif(abs(texture2D(captureLabels,vMapUv).r*255.0-captureLayer)>0.5)discard;');
  };
  mat.customProgramCacheKey=()=> 'bund-skyline-layer-v1';
  const mesh=new THREE.Mesh(g,mat);mesh.name='Photographic skyline: '+layer.name;scene.add(mesh);
  surfaces.push({layer,bearing,coords,g});
 }
 // One photograph has no information behind foreground objects. Wide-baseline
 // layer motion would open large disocclusion holes. Progressively reduce the
 // per-building parallax to a single geographic plane past the source region.
 // This is an explicit appearance LOD, not an accurate novel-view solution.
 let weight=-1;
 function update(camera){
  const displacement=Math.hypot(camera.position.x-m.anchor[0],camera.position.z-m.anchor[1]);
  const w=1/(1+Math.pow(displacement/35,4));if(Math.abs(w-weight)<.001)return;weight=w;
  for(const {layer,bearing,coords,g} of surfaces){
   const angle=THREE.MathUtils.lerp(m.heading,bearing,w),distance=THREE.MathUtils.lerp(1000,layer.distance,w);
   for(let i=0;i<coords.length;i++){
    const [x,y]=coords[i],theta=Math.atan((x-480)/m.f)+m.heading,r=distance/Math.cos(theta-angle);
    g.attributes.position.setXYZ(i,m.anchor[0]+r*Math.cos(theta),r*(m.baseY-y)/m.fy,m.anchor[1]+r*Math.sin(theta));
   }
   g.attributes.position.needsUpdate=true;g.computeBoundingSphere();
  }
 }
 update({position:{x:m.anchor[0],z:m.anchor[1]}});
 return {mode:'layered',layers:m.layers.length,triangles:m.layers.length*2,proxySupport:m.proxy_depth_support_fraction??null,night,update,parallaxWeight:()=>weight};
}
