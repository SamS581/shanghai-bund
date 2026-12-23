import * as THREE from 'three';
import {shoreline,promenade} from './geography.js';
export function addNightLighting(scene,mappedLamps=null){
 const c=document.createElement('canvas');c.width=c.height=64;const ctx=c.getContext('2d');
 const glow=ctx.createRadialGradient(32,32,0,32,32,32);glow.addColorStop(0,'rgba(255,222,157,.8)');glow.addColorStop(.18,'rgba(255,209,127,.32)');glow.addColorStop(.6,'rgba(255,177,90,.045)');glow.addColorStop(1,'rgba(255,177,90,0)');ctx.fillStyle=glow;ctx.fillRect(0,0,64,64);
 const tex=new THREE.CanvasTexture(c);tex.colorSpace=THREE.SRGBColorSpace;
 const lights=[],glows=[];
 for(let i=0;i<5;i++){const light=new THREE.PointLight(0xffd299,48,22,2);scene.add(light);lights.push(light);const s=new THREE.Sprite(new THREE.SpriteMaterial({map:tex,transparent:true,blending:THREE.AdditiveBlending,depthWrite:false}));s.scale.set(2.0,2.0,1);scene.add(s);glows.push(s);}
 return {update(camera){const nearest=Math.round((camera.position.z+430)/24)*24-430;const selected=mappedLamps?[...mappedLamps].sort((a,b)=>Math.abs(a[2]-camera.position.z)-Math.abs(b[2]-camera.position.z)).slice(0,lights.length):null;for(let i=0;i<lights.length;i++){let z=nearest+(i-2)*24,x=shoreline(z)[0]-1.1;const loc=selected?.[i]??[x,4.2,z];lights[i].position.set(...loc);glows[i].position.set(...loc);}}};
}
