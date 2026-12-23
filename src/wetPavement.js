// Optional wet-night appearance inspired by the real wet deck in the CC0
// 2018 panorama. One real planar reflection, roughened and blended with
// the existing physically based paving, not a painted reflection sprite.
import * as THREE from 'three';
import {Reflector} from 'three/addons/objects/Reflector.js';
import {promenade,shoreline} from './geography.js';
import northDeck from '../data/north-deck-layout.json' with {type:'json'};
import {reflectionDue} from './quality.js';
function shape(ring){return new THREE.Shape(ring.map(([x,z])=>new THREE.Vector2(x,-z)));}
export function createWetPavement(scene,river,mainCamera,quality){
 const a=[],b=[];for(let z=-410;z<=370;z+=3){const p=promenade(z),w=shoreline(z)[0];a.push([Math.max(p.west,p.walkWest-.5),z]);b.push([Math.min(w-1.4,p.walkEast),z]);}
 const geo=new THREE.ShapeGeometry([shape(a.concat(b.reverse())),shape(northDeck.ring)]);
 const shader={name:'Wet pavement reflection',uniforms:{color:{value:null},tDiffuse:{value:null},textureMatrix:{value:null},time:{value:0}},vertexShader:`
 uniform mat4 textureMatrix;varying vec4 projective;varying vec3 worldPos;
 void main(){projective=textureMatrix*vec4(position,1.);worldPos=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
 `,fragmentShader:`
 uniform vec3 color;uniform sampler2D tDiffuse;uniform float time;varying vec4 projective;varying vec3 worldPos;
 float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453123);}
 float noise(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);return mix(mix(hash(i),hash(i+vec2(1.,0.)),f.x),mix(hash(i+vec2(0.,1.)),hash(i+vec2(1.,1.)),f.x),f.y);}
 void main(){
  vec2 q=projective.xy/projective.w, pos=worldPos.xz;
  if(any(lessThan(q,vec2(.004)))||any(greaterThan(q,vec2(.996))))discard;
  float large=noise(pos*.31),small=noise(pos*vec2(2.2,.9)),wet=smoothstep(.17,.75,.68*large+.32*small);
  float angle=abs(normalize(cameraPosition-worldPos).y);float fresnel=.055+.945*pow(1.-angle,5.);
  vec2 jitter=vec2(noise(pos*12.4)-.5,noise(pos*8.3+3.1)-.5)*.005;
  q+=jitter;
  vec2 r=vec2(.0018,.0125)*(1.2-.48*wet);
  vec3 reflected=texture2D(tDiffuse,q).rgb*.36;
  reflected+=(texture2D(tDiffuse,q+vec2(r.x,0.)).rgb+texture2D(tDiffuse,q-vec2(r.x,0.)).rgb)*.13;
  reflected+=(texture2D(tDiffuse,q+vec2(0.,r.y)).rgb+texture2D(tDiffuse,q-vec2(0.,r.y)).rgb)*.12;
  reflected+=(texture2D(tDiffuse,q+vec2(r.x,r.y)).rgb+texture2D(tDiffuse,q-vec2(r.x,r.y)).rgb)*.07;
  float alpha=clamp((.13+.83*fresnel)*(.50+.50*wet),0.,.68);
  gl_FragColor=vec4(reflected*color,alpha);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
 }`};
 const size=quality==='high'?512:quality==='low'?256:384;
 const wet=new Reflector(geo,{textureWidth:size,textureHeight:size,multisample:0,clipBias:.002,color:0xd5d3cd,shader});
 wet.rotation.x=-Math.PI/2;wet.position.y=.043;wet.material.transparent=true;wet.material.depthWrite=false;wet.renderOrder=2;scene.add(wet);
 const inner=wet.onBeforeRender,waterInner=river.onBeforeRender;let renders=0,frames=Infinity,p=new THREE.Vector3(),q=new THREE.Quaternion();
 wet.onBeforeRender=function(...args){const cam=args[2];if(cam!==mainCamera)return;if(!reflectionDue({framesSince:frames,positionDelta:cam.position.distanceTo(p),angularDelta:cam.quaternion.angleTo(q),quality})){frames++;return;}
 const prev=river.visible;river.visible=false;try{inner.apply(this,args);renders++;frames=0;p.copy(cam.position);q.copy(cam.quaternion);}finally{river.visible=prev;}};
 river.onBeforeRender=function(...args){const prior=wet.visible;wet.visible=false;try{return waterInner.apply(this,args);}finally{wet.visible=prior;}};
 return {mesh:wet,stats:()=>({reflectionResolution:size,renders,triangles:geo.index.count/3})};
}
