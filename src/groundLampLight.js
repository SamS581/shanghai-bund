// Ground illumination calibrated to independent actual night photographs.
// Evaluate world-space Lambert cosine / inverse-square attenuation at the
// surveyed shade centers; daylight and dusk remain unmodified. This is an
// inferred lighting model and does not claim surveyed photometry.
import {measuredLamps} from './routeFixtures.js';
export function applyGroundLampLight(geometry,worldOffset,fit){
 const positions=geometry.getAttribute('position'), colors=new Float32Array(positions.count*3);
 for(let i=0;i<positions.count;i++){
  if(!fit){colors.set([1,1,1],3*i);continue;}
  const x=positions.getX(i)+worldOffset.x,z=positions.getZ(i)+worldOffset.z;
  let flux=0;
  for(const {x:lx,z:lz,h} of measuredLamps){
   if(Math.abs(z-lz)>36||Math.abs(x-lx)>36)continue;
   const d=(x-lx)**2+(z-lz)**2;flux+=h**3/Math.pow(d+h*h,1.5);
  }
  for(let c=0;c<3;c++)colors[3*i+c]=Math.min(1.25,fit.ambientRGB[c]+fit.lampRGB[c]*flux);
 }
 const attr=geometry.getAttribute('color');
 if(attr&&attr.count===positions.count){attr.array.set(colors);attr.needsUpdate=true;}
 else geometry.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));
}
import * as THREE from 'three';
