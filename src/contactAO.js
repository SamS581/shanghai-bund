import * as THREE from 'three';
import {Pass,FullScreenQuad} from 'three/addons/postprocessing/Pass.js';
// A limited-radius, view-space contact occlusion pass. It supplements actual
// shadow maps under vegetation and recessed façades; no long-range halo.
export class ContactAOPass extends Pass{
 constructor(camera){super();this.camera=camera;this.material=new THREE.ShaderMaterial({
 uniforms:{tDiffuse:{value:null},tDepth:{value:null},projectionInverse:{value:new THREE.Matrix4()},resolution:{value:new THREE.Vector2(1,1)},radius:{value:.85},strength:{value:.65}},
 vertexShader:'varying vec2 vUv;void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',
 fragmentShader:'uniform sampler2D tDiffuse,tDepth;uniform mat4 projectionInverse;uniform vec2 resolution;uniform float radius,strength;varying vec2 vUv;vec3 pos(vec2 u,float d){vec4 p=projectionInverse*vec4(u*2.-1.,d*2.-1.,1.);return p.xyz/max(.00001,p.w);}void main(){vec4 color=texture2D(tDiffuse,vUv);float dep=texture2D(tDepth,vUv).r;if(dep>.99995){gl_FragColor=color;return;}vec3 center=pos(vUv,dep);vec3 n=normalize(cross(dFdx(center),dFdy(center)));if(n.z<-.3)n=-n;float screenRadius=clamp(radius*resolution.y/(max(1.,-center.z)*1.45),2.,24.);float occlusion=0.;float total=0.;for(int i=0;i<8;i++){float angle=6.2831853*(float(i)+.5)/8.;vec2 d=vec2(cos(angle),sin(angle));for(int j=1;j<=2;j++){vec2 uv=vUv+d*screenRadius*float(j)*.5/resolution;if(any(lessThan(uv,vec2(0.)))||any(greaterThan(uv,vec2(1.))))continue;float z=texture2D(tDepth,uv).r;if(z>.99995)continue;vec3 delta=pos(uv,z)-center;float dist=length(delta);if(dist>.055&&dist<radius){float occ=max(0.,dot(n,delta/dist)-.12);occlusion+=occ*(1.-smoothstep(radius*.35,radius,dist));}total+=1.;}}float ao=1.-strength*clamp(occlusion/max(1.,total)*2.8,0.,.48);gl_FragColor=vec4(color.rgb*ao,color.a);}',
 depthTest:false,depthWrite:false,toneMapped:false});this.quad=new FullScreenQuad(this.material);}
 setSize(w,h){this.material.uniforms.resolution.value.set(w,h);}
 render(renderer,writeBuffer,readBuffer){const u=this.material.uniforms;u.tDiffuse.value=readBuffer.texture;u.tDepth.value=readBuffer.depthTexture;u.projectionInverse.value.copy(this.camera.projectionMatrixInverse);renderer.setRenderTarget(this.renderToScreen?null:writeBuffer);if(this.clear)renderer.clear();this.quad.render(renderer);}
 dispose(){this.material.dispose();this.quad.dispose();}
}
