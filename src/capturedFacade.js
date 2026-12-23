import * as THREE from 'three';
import {assetUrl} from './assets.js';
import meshData from '../data/reconstruction/telegraph-capture-surface.json' with {type:'json'};
import pointData from '../data/reconstruction/telegraph-capture-points.json' with {type:'json'};

// Experimental, approximate geographic alignment of actual COLMAP data.
// This is a limited sparse 2.5D surface rather than a dense mesh or splat.
export async function buildCapturedFacade(scene,{showPoints=false}={}){
 const tex=await new THREE.TextureLoader().loadAsync(assetUrl('photos/telegraph-capture-night.webp'));
 tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
 const geo=new THREE.BufferGeometry();
 geo.setAttribute('position',new THREE.Float32BufferAttribute(meshData.positions,3));
 geo.setAttribute('uv',new THREE.Float32BufferAttribute(meshData.uv,2));geo.setIndex(meshData.indices);geo.computeVertexNormals();geo.computeBoundingSphere();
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
 return {...meshData.stats,pointCount:pointData.positions.length/3};
}
