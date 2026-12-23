import * as THREE from 'three';
import {assetUrl} from './assets.js';
import meshData from '../data/reconstruction/telegraph-capture-surface.json' with {type:'json'};
import pointData from '../data/reconstruction/telegraph-capture-points.json' with {type:'json'};
import grid from '../data/reconstruction/telegraph-capture-relief.json' with {type:'json'};

// Experimental, approximate geographic alignment of actual COLMAP data.
// This is a limited sparse 2.5D surface rather than a dense mesh or splat.
function decode16(base64,signed=false){
 const a=Uint8Array.from(atob(base64),c=>c.charCodeAt(0));const v=new DataView(a.buffer);
 return Array.from({length:a.length/2},(_,i)=>signed?v.getInt16(i*2,true):v.getUint16(i*2,true));
}
function regularizedGeometry(grid){
 const depth=decode16(grid.depthMillimetersLE,true),uv=decode16(grid.uv16LE),pos=[],idx=[];
 const {nx,ny,minU,maxU,minY,maxY,worldCenter,worldRight,worldNormal}=grid;
 for(let iy=0;iy<ny;iy++)for(let ix=0;ix<nx;ix++){
  const u=minU+(maxU-minU)*ix/(nx-1),y=minY+(maxY-minY)*iy/(ny-1),d=depth[iy*nx+ix]/1000;
  pos.push(worldCenter[0]+worldRight[0]*u+worldNormal[0]*d,y,worldCenter[2]+worldRight[2]*u+worldNormal[2]*d);
  if(ix<nx-1&&iy<ny-1){const a=iy*nx+ix,b=a+1,c=a+nx,e=c+1;idx.push(a,b,c,b,e,c);}
 }
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));
 g.setAttribute('uv',new THREE.Float32BufferAttribute(uv.map(v=>v/65535),2));g.setIndex(idx);g.computeVertexNormals();g.computeBoundingSphere();return g;
}
export async function buildCapturedFacade(scene,{showPoints=false,raw=false,dense=false}={}){
 const tex=await new THREE.TextureLoader().loadAsync(assetUrl('photos/telegraph-capture-night.webp'));
 tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
 const model=dense&&!raw?(await import('../data/reconstruction/telegraph-capture-dense.json')).default:grid;
 const geo=raw?new THREE.BufferGeometry():regularizedGeometry(model);
 if(raw){geo.setAttribute('position',new THREE.Float32BufferAttribute(meshData.positions,3));
 geo.setAttribute('uv',new THREE.Float32BufferAttribute(meshData.uv,2));geo.setIndex(meshData.indices);geo.computeVertexNormals();geo.computeBoundingSphere();}
 const material=new THREE.MeshBasicMaterial({map:tex,alphaTest:.5,side:THREE.DoubleSide,toneMapped:false});
 const mesh=new THREE.Mesh(geo,material);mesh.name='Telegraph: captured night facade';scene.add(mesh);
 if(showPoints){
  const pgeo=new THREE.BufferGeometry(),colors=[],c=new THREE.Color();
  pgeo.setAttribute('position',new THREE.Float32BufferAttribute(pointData.positions,3));
  for(let i=0;i<pointData.colors.length;i+=3){
   c.setRGB(pointData.colors[i]/255,pointData.colors[i+1]/255,pointData.colors[i+2]/255,THREE.SRGBColorSpace);
   colors.push(c.r,c.g,c.b);
  }
  pgeo.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
  // Diagnostic overlay is intentionally visible through the fallback proxy.
  const points=new THREE.Points(pgeo,new THREE.PointsMaterial({size:.16,vertexColors:true,toneMapped:false,depthTest:false,depthWrite:false}));
  points.renderOrder=1000;points.name='Telegraph: alignment diagnostic captured points';scene.add(points);
 }
 return {...(raw?meshData.stats:model.stats),mode:raw?'raw':dense?'dense':'regularized',triangles:geo.index.count/3,pointCount:pointData.positions.length/3};
}
