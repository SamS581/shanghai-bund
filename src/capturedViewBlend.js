// Depth-tested blending of neighboring calibrated video photographs onto
// the same selected reconstructed mesh. Does not invent unseen geometry.
import * as THREE from 'three';
const NEAR=.15,FAR=150;
export function createCapturedViewBlend(data,renderer){
 const {views,meshes}=data,targets=[],projectors=[];
 const oldTarget=renderer.getRenderTarget(),shadow=renderer.shadowMap.enabled;renderer.shadowMap.enabled=false;
 for(let i=0;i<views.length;i++){
  const v=views[i],mesh=meshes[i],camera=new THREE.PerspectiveCamera(v.verticalFov,v.sourceSize[0]/v.sourceSize[1],NEAR,FAR);
  camera.position.fromArray(v.camera);camera.up.fromArray(v.up);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...v.forward)));camera.updateMatrixWorld(true);
  const scene=new THREE.Scene(),material=new THREE.MeshBasicMaterial({map:mesh.material.map,side:THREE.DoubleSide,alphaTest:.35});
  mesh.updateMatrixWorld(true);const clone=new THREE.Mesh(mesh.geometry,material);clone.matrixAutoUpdate=false;clone.matrix.copy(mesh.matrixWorld);scene.add(clone);
  const w=640,h=Math.round(w*v.sourceSize[1]/v.sourceSize[0]),target=new THREE.WebGLRenderTarget(w,h,{depthBuffer:true,stencilBuffer:false,minFilter:THREE.NearestFilter,magFilter:THREE.NearestFilter});
  target.depthTexture=new THREE.DepthTexture(w,h,THREE.UnsignedIntType);target.depthTexture.minFilter=target.depthTexture.magFilter=THREE.NearestFilter;
  renderer.setRenderTarget(target);renderer.clear();renderer.render(scene,camera);targets.push(target);
  projectors.push({matrix:new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix,camera.matrixWorldInverse),pos:camera.position.clone(),tex:mesh.material.map,depth:target.depthTexture,direction:new THREE.Vector3(...v.forward).normalize()});material.dispose();
 }
 renderer.setRenderTarget(oldTarget);renderer.shadowMap.enabled=shadow;
 const debug={value:0},enabled={value:1},materials=[];
 for(let i=0;i<meshes.length;i++){
  const m=meshes[i],base=m.material;m.geometry.computeVertexNormals();const c=m.geometry.getAttribute('color');m.geometry.setAttribute('patchTint',c);
  const uniforms={baseMap:{value:base.map},debug,enabled,mapA:{value:base.map},mapB:{value:base.map},depthA:{value:targets[i].depthTexture},depthB:{value:targets[i].depthTexture},projA:{value:new THREE.Matrix4()},projB:{value:new THREE.Matrix4()},posA:{value:new THREE.Vector3()},posB:{value:new THREE.Vector3()},weightA:{value:0},weightB:{value:0}};
  const shader=new THREE.ShaderMaterial({uniforms,side:THREE.DoubleSide,transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,toneMapped:false,
   vertexShader:`
   attribute vec4 patchTint;varying vec2 baseUV;varying vec4 tint;varying vec3 wp,wn;
   uniform mat4 projA,projB;varying vec4 uvA,uvB;
   void main(){vec4 w=modelMatrix*vec4(position,1.);wp=w.xyz;wn=normalize(mat3(modelMatrix)*normal);
   baseUV=uv;tint=patchTint;uvA=projA*w;uvB=projB*w;gl_Position=projectionMatrix*viewMatrix*w;}
   `,fragmentShader:`
   uniform sampler2D baseMap,mapA,mapB,depthA,depthB;uniform vec3 posA,posB;uniform float weightA,weightB,debug,enabled;
   varying vec2 baseUV;varying vec4 tint;varying vec3 wp,wn;varying vec4 uvA,uvB;
   float linearD(float z){return .15*150./(150.-z*(150.-.15));}
   vec4 sourceSample(sampler2D map,sampler2D depthMap,vec4 clip,vec3 pos,float weight){
     if(clip.w<.001||weight<.001)return vec4(0.);
     vec3 ndc=clip.xyz/clip.w;vec2 p=ndc.xy*.5+.5;
     if(any(lessThan(p,vec2(.002)))||any(greaterThan(p,vec2(.998)))||abs(ndc.z)>1.)return vec4(0.);
     vec4 photo=texture2D(map,p);float z=texture2D(depthMap,p).r;
     if(z>.9999||photo.a<.4)return vec4(0.);
     float d=abs(linearD(ndc.z*.5+.5)-linearD(z));
     float tol=.20+.008*clip.w;float agree=1.-smoothstep(tol,tol*2.1,d);
     float incidence=smoothstep(.06,.40,abs(dot(normalize(wn),normalize(pos-wp))));
     float edge=smoothstep(0.,.035,min(min(p.x,p.y),min(1.-p.x,1.-p.y)));
     return vec4(photo.rgb,weight*photo.a*agree*incidence*edge);
   }
   void main(){vec4 base=texture2D(baseMap,baseUV);float alpha=base.a*tint.a;if(alpha<.025)discard;
     vec4 a=sourceSample(mapA,depthA,uvA,posA,weightA*enabled),b=sourceSample(mapB,depthB,uvB,posB,weightB*enabled);
     float sum=1.+a.a+b.a;vec3 color=(base.rgb+a.rgb*a.a+b.rgb*b.a)/sum;
     if(debug>.5)color=mix(base.rgb*.33,vec3(.07,1.,.20),clamp((a.a+b.a)*1.45,0.,1.));
     gl_FragColor=vec4(color,alpha);
     #include <colorspace_fragment>
   }`});m.material=shader;materials.push({uniforms});
 }
 let active={primary:-1,neighbors:[],weights:[]};
 function update(camera,nearest){
  const p=projectors[nearest],neighbors=projectors.map((q,i)=>({i,d:q.pos.distanceTo(p.pos),look:q.direction.dot(p.direction),cameraDistance:q.pos.distanceTo(camera.position)})).filter(q=>q.i!==nearest&&q.d<42&&q.look>.25).sort((a,b)=>a.cameraDistance-b.cameraDistance).slice(0,2);
  const u=materials[nearest].uniforms;
  for(const [j,key] of [[0,'A'],[1,'B']]){
   const n=neighbors[j],source=projectors[n?.i??nearest],weight=n?Math.max(0,1-n.cameraDistance/53)*Math.max(0,n.look)*.7:0;
   u['map'+key].value=source.tex;u['depth'+key].value=source.depth;u['proj'+key].value.copy(source.matrix);u['pos'+key].value.copy(source.pos);u['weight'+key].value=weight;
  }
  active={primary:nearest,neighbors:neighbors.map(n=>n.i),weights:[u.weightA.value,u.weightB.value]};
 }
 return {update,setEnabled:b=>enabled.value=b?1:0,setDebug:b=>debug.value=b?1:0,stats:()=>({...active,enabled:enabled.value>0,projectors:targets.length}),dispose(){for(const t of targets)t.dispose();}};
}
