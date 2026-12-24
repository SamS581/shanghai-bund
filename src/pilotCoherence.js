import * as THREE from 'three';
import lampData from '../data/reconstruction/mapillary-pilot-lamps.json' with {type:'json'};
import {assetUrl} from './assets.js';
// Shared static geometry: measured colored landscape points, fitted lamp centers,
// modeled railing cross-section and estimated water elevation. The background
// image layer is separate and deliberately not represented as true depth.
export async function createPilotCoherence(groundY,viewportHeight){
 const loader=new THREE.TextureLoader(),stone=await loader.loadAsync(assetUrl('materials/waterfront-granite-color.webp'));
 const waterTile=await loader.loadAsync(assetUrl('mapillaryPilot/water-tile.webp'));waterTile.colorSpace=THREE.SRGBColorSpace;waterTile.wrapS=waterTile.wrapT=THREE.RepeatWrapping;waterTile.anisotropy=4;
 stone.colorSpace=THREE.SRGBColorSpace;stone.wrapS=stone.wrapT=THREE.RepeatWrapping;stone.anisotropy=8;
 const payload=await fetch(assetUrl('mapillaryPilot/static-surfels.gz'));
 const bytes=await new Response(payload.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),n=new DataView(bytes).getUint32(0,true),raw=new Float32Array(bytes,4);
 if(raw.length!==n*7)throw Error('Invalid static surfel payload');
 const pos=[],col=[],radius=[];
 for(let i=0;i<n;i++){pos.push(raw[i*7],raw[i*7+1],raw[i*7+2]);const c=new THREE.Color().setRGB(raw[i*7+3],raw[i*7+4],raw[i*7+5],THREE.SRGBColorSpace);col.push(c.r,c.g,c.b);radius.push(raw[i*7+6])}
 const pointsGeo=new THREE.BufferGeometry();pointsGeo.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));pointsGeo.setAttribute('color',new THREE.Float32BufferAttribute(col,3));pointsGeo.setAttribute('radius',new THREE.Float32BufferAttribute(radius,1));pointsGeo.computeBoundingSphere();
 const pointScale={value:viewportHeight/Math.tan(THREE.MathUtils.degToRad(68/2))};
 const pointsMat=new THREE.ShaderMaterial({uniforms:{pointScale,diag:{value:0}},vertexShader:`attribute float radius;attribute vec3 color;varying vec3 vColor;varying float vAngle; uniform float pointScale; void main(){vColor=color;vAngle=fract(sin(dot(position,vec3(12.9898,78.233,37.719)))*43758.5453)*6.28318;vec4 mv=modelViewMatrix*vec4(position,1.);gl_PointSize=clamp(radius*pointScale/max(.1,-mv.z),1.5,26.);gl_Position=projectionMatrix*mv;}`,fragmentShader:`varying vec3 vColor;varying float vAngle;uniform int diag;void main(){vec2 p=gl_PointCoord*2.-1.;mat2 r=mat2(cos(vAngle),-sin(vAngle),sin(vAngle),cos(vAngle));p=r*p;float d=dot(p*vec2(1.,1.65),p*vec2(1.,1.65));if(d>.99)discard;float shade=.85+.15*(1.-d);gl_FragColor=vec4(diag==1?vec3(.04,.85,.16):vColor*shade,1.);
 #include <colorspace_fragment>
 }`,transparent:false,depthWrite:true});
 const pointsDiag=pointsMat.clone();pointsDiag.uniforms.pointScale=pointScale;pointsDiag.uniforms.diag.value=1;
 const shared=new THREE.Group(),diagShared=new THREE.Group();
 const dark=new THREE.MeshStandardMaterial({color:0x353536,roughness:.62,metalness:.34});
 const hand=new THREE.MeshStandardMaterial({color:0x484748,roughness:.39,metalness:.43});
 const granite=new THREE.MeshStandardMaterial({map:stone,color:0xa6a2a2,roughness:.9});
 const planterMat=new THREE.MeshStandardMaterial({map:stone,color:0x79736b,roughness:.9});
 const lampMat=new THREE.MeshBasicMaterial({color:0xffedb5,toneMapped:false});
 const lampEdge=new THREE.MeshStandardMaterial({color:0x514d41,roughness:.55});
 const diagMat=new THREE.MeshBasicMaterial({color:0xc9802d,toneMapped:false});
 const up=new THREE.Vector3(0,1,0);
 const fixtures=[{x:13.584,z:-22.734,h:4.05,width:.48,height:.71,kind:'pole-seed'},...lampData.fixtures.map(f=>({x:f.centerWorldM[0],z:f.centerWorldM[2],h:f.heightAboveFittedGroundM,width:Math.min(.53,f.diameterEstimateM),height:Math.min(.78,f.luminousHeightEstimateM),kind:'fitted'})),{x:12.22,z:-53.6,h:4.05,width:.48,height:.71,kind:'estimated'},{x:11.8,z:-63.9,h:4.05,width:.48,height:.71,kind:'estimated'}].sort((a,b)=>b.z-a.z);
 function edge(z){for(let i=0;i<fixtures.length-1;i++){const a=fixtures[i],b=fixtures[i+1];if(z<=a.z&&z>=b.z)return THREE.MathUtils.lerp(a.x,b.x,(z-a.z)/(b.z-a.z))}return z>fixtures[0].z?fixtures[0].x+(z-fixtures[0].z)*.045:fixtures.at(-1).x+(z-fixtures.at(-1).z)*.045}
 function piece(geometry,material,x,y,z,angle=0){
  const m=new THREE.Mesh(geometry,material);m.position.set(x,y,z);m.rotation.y=angle;shared.add(m);const d=m.clone();d.material=diagMat;diagShared.add(d);return m;
 }
 function beam(a,b,r,material,rect=false){const A=new THREE.Vector3(...a),B=new THREE.Vector3(...b),q=B.clone().sub(A),len=q.length(),mid=A.clone().lerp(B,.5),g=rect?new THREE.BoxGeometry(r,len,r*.68):new THREE.CylinderGeometry(r,r,len,10);
  const m=piece(g,material,mid.x,mid.y,mid.z);m.quaternion.setFromUnitVectors(up,q.normalize());diagShared.children.at(-1).quaternion.copy(m.quaternion);}
 function placePier(x,z){const y=groundY(x,z);piece(new THREE.BoxGeometry(.68,1.02,.68),granite,x,y+.51,z);piece(new THREE.BoxGeometry(.76,.075,.75),granite,x,y+1.02,z);}
 for(let z=-65;z<-18;z+=1.30){
  const z1=Math.min(-18,z+1.30),x=edge(z),x1=edge(z1),y=groundY(x,z),y1=groundY(x1,z1),mid=(z+z1)/2,angle=Math.atan2(x1-x,z1-z),len=Math.hypot(x1-x,z1-z);
  piece(new THREE.BoxGeometry(.42,.23,len+.015),granite,(x+x1)/2-.08,(y+y1)/2+.115,mid,angle);
  piece(new THREE.BoxGeometry(.65,2.2,len+.015),granite,(x+x1)/2+.35,(y+y1)/2-1.0,mid,angle);
  beam([x,y+1.04,z],[x1,y1+1.04,z1],.040,hand);
  for(const h of [.37,.53,.69,.85]){const sl=.27*(1-(h-.23)/.82);beam([x-sl,y+h,z],[x1-sl,y1+h,z1],.014,dark)}
  beam([x-.32,y+.23,z],[x-.018,y+1.04,z],.079,dark,true);
 }
 for(const f of fixtures){const x=f.x,z=f.z,y=groundY(x,z),h=f.h,shadeH=f.height,shadeR=f.width/2;
  placePier(x,z);beam([x,y+1.045,z],[x,y+h-shadeH/2,z],.040,dark);
  piece(new THREE.CylinderGeometry(shadeR,shadeR*.60,shadeH,12),lampMat,x,y+h,z);
  piece(new THREE.CylinderGeometry(shadeR*1.013,shadeR*1.013,.035,12),lampEdge,x,y+h+shadeH/2,z);
  piece(new THREE.CylinderGeometry(shadeR*.60,shadeR*.50,.055,12),lampEdge,x,y+h-shadeH/2-.025,z);
  for(let k=0;k<4;k++){const ang=k*Math.PI/2,dx=Math.cos(ang),dz=Math.sin(ang);beam([x+dx*shadeR*.60,y+h-shadeH/2,z+dz*shadeR*.60],[x+dx*shadeR,y+h+shadeH/2,z+dz*shadeR],.010,lampEdge)}
 }
 // Conservative planter retaining edges follow observed near west foliage.
 const planting=[{x:-3.6,z:-22.5,len:8.0},{x:-3.9,z:-35.5,len:10.0},{x:-3.7,z:-47.8,len:8.5},{x:-4.2,z:-57,len:6.5}];
 for(const f of planting){const y=groundY(f.x,f.z);piece(new THREE.BoxGeometry(2.1,.43,f.len),planterMat,f.x,y+.215,f.z);piece(new THREE.BoxGeometry(2.22,.08,f.len+.08),granite,f.x,y+.46,f.z)}
 const waterPos=[],waterIx=[];
 for(let i=0;i<=40;i++){const z=-190+i*8.0;waterPos.push(edge(THREE.MathUtils.clamp(z,-65,-18))+.68,-5.6,z,1100,-5.6,z);if(i>0){const j=i*2;waterIx.push(j-2,j,j-1,j-1,j,j+1)}}
 const waterGeo=new THREE.BufferGeometry();waterGeo.setAttribute('position',new THREE.Float32BufferAttribute(waterPos,3));waterGeo.setIndex(waterIx);
 function water(texture,pose,diag){if(diag)return new THREE.Mesh(waterGeo,new THREE.MeshBasicMaterial({color:0x45a2c2,side:THREE.DoubleSide}));
 const R=pose.rotationCameraToWorld,m=new THREE.Matrix3().set(R[0][0],R[1][0],R[2][0],R[0][1],R[1][1],R[2][1],R[0][2],R[1][2],R[2][2]);
 const mat=new THREE.ShaderMaterial({side:THREE.DoubleSide,uniforms:{photo:{value:texture},source:{value:new THREE.Vector3(...pose.cameraLocalM)},rot:{value:m},waterTile:{value:waterTile}},vertexShader:`varying vec3 worldP;void main(){vec4 p=modelMatrix*vec4(position,1.);worldP=p.xyz;gl_Position=projectionMatrix*viewMatrix*p;}`,fragmentShader:`varying vec3 worldP;uniform sampler2D photo,waterTile;uniform vec3 source;uniform mat3 rot;void main(){vec3 r=normalize(rot*(worldP-source));float u=fract(atan(r.x,-r.z)/6.28318530718+1.);float v=.5+asin(clamp(r.y,-1.,1.))/3.14159265359;vec3 c=texture2D(photo,vec2(u,v)).rgb;vec3 nearWater=texture2D(waterTile,worldP.xz/6.5).rgb;float farWeight=smoothstep(22.,65.,distance(worldP.xz,source.xz));c=mix(nearWater,c,farWeight);gl_FragColor=vec4(c,1.);
 #include <colorspace_fragment>
 }`});return new THREE.Mesh(waterGeo,mat)}
 function add(scene,texture,pose,diag=false,only=false,includeSurfels=true){if(includeSurfels){const q=new THREE.Points(pointsGeo,diag?pointsDiag:pointsMat);q.frustumCulled=false;scene.add(q)}if(!only){scene.add((diag?diagShared:shared).clone());scene.add(water(texture,pose,diag));scene.add(new THREE.HemisphereLight(0xb5c8f7,0x78604f,1.6),new THREE.DirectionalLight(0xffdaab,.75));}}
 return {add,edge,fixtures,surfels:n,pointScale};
}
