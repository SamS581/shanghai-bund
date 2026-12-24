// Shared route geometry. Lamp shade positions are triangulated; rail profile,
// plinths, wall and unobserved pieces remain measured/photo-guided estimates.
import * as THREE from 'three';
import route from '../data/reconstruction/mapillary-route-490.json';
import lampData from '../data/reconstruction/mapillary-route-lamps.json';
import farLampData from '../data/reconstruction/mapillary-far-south-lamps.json';
import nextLampData from '../data/reconstruction/mapillary-next-south-lamps.json';
import northLampData from '../data/reconstruction/mapillary-next-north-lamps.json';
import fullLampData from '../data/reconstruction/mapillary-490-south-lamps.json';
export const routeGround=route.ground;
export const routeAnchors=route.views.map(q=>new THREE.Vector3(...q.pose.cameraLocalM)).sort((a,b)=>a.z-b.z);
export const routeZ=[routeAnchors[0].z,routeAnchors.at(-1).z];
export function groundY(x,z){
 let [a,b,c]=route.ground.planeYXZ,y=a*x+b*z+c;
 for(const band of route.ground.planeBands??[]){const [a,b,c]=band.planeYXZ,[l,h]=band.blendZ;y=THREE.MathUtils.lerp(y,a*x+b*z+c,THREE.MathUtils.smoothstep(z,l,h))}
 return y;
}
export function centerX(z){
 for(let i=1;i<routeAnchors.length;i++){const a=routeAnchors[i-1],b=routeAnchors[i];if(z>=a.z&&z<=b.z)return THREE.MathUtils.lerp(a.x,b.x,(z-a.z)/Math.max(1e-6,b.z-a.z))}
 return z<routeZ[0]?routeAnchors[0].x:routeAnchors.at(-1).x;
}
function offsetAt(nodes,z){
 if(z<nodes[0].zM)return nodes[0].offsetM;if(z>nodes.at(-1).zM)return nodes.at(-1).offsetM;
 for(let i=1;i<nodes.length;i++){const a=nodes[i-1],b=nodes[i];if(z>=a.zM&&z<=b.zM)return THREE.MathUtils.lerp(a.offsetM,b.offsetM,(z-a.zM)/(b.zM-a.zM))}
 return nodes.at(-1).offsetM;
}
export function edgeX(z){
 const north=route.railNorthExtension?.nodes,south=route.railExtension?.nodes;
 if(north?.length&&z<north.at(-1).zM)return centerX(z)+Math.max(3.5,offsetAt(north,z));
 if(south?.length&&z>12)return centerX(z)+Math.max(3.5,offsetAt(south,z));
 const old=11.8+(z+63.9)*.045,n=route.rail.xAtZMinus64+route.rail.dxDz*(z+64),w=THREE.MathUtils.smoothstep(-z,58,72);return THREE.MathUtils.lerp(old,n,w);
}
export const measuredLamps=[...lampData.fixtures,...farLampData.fixtures,...nextLampData.fixtures.filter(f=>f.centerWorldM[2]>112),...northLampData.fixtures,...fullLampData.fixtures].map(f=>({x:f.centerWorldM[0],z:f.centerWorldM[2],h:f.heightAboveFittedGroundM,w:THREE.MathUtils.clamp(f.diameterEstimateM*.76,.34,.68),H:THREE.MathUtils.clamp(f.luminousHeightEstimateM*.80,.44,.76)}));
function matrixBeam(A,B){
 const a=new THREE.Vector3(...A),b=new THREE.Vector3(...B),dir=b.clone().sub(a),q=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),dir.clone().normalize());
 return new THREE.Matrix4().compose(a.add(b).multiplyScalar(.5),q,new THREE.Vector3(1,dir.length(),1));
}
function instances(geometry,material,matrices){
 const mesh=new THREE.InstancedMesh(geometry,material,matrices.length);matrices.forEach((m,i)=>mesh.setMatrixAt(i,m));mesh.instanceMatrix.needsUpdate=true;return mesh;
}
export function createRouteFixtures({scene,origin,stone,seawall,zmin=routeZ[0],zmax=routeZ[1],enableWall=true}){
 const group=new THREE.Group();group.position.copy(origin).multiplyScalar(-1);scene.add(group);
 const metal=new THREE.MeshBasicMaterial({color:0x3a3c3c,toneMapped:false}),granite=new THREE.MeshBasicMaterial({map:stone,color:0xdbdbd8,toneMapped:false}),frame=new THREE.MeshBasicMaterial({color:0x514c43,toneMapped:false});
 const beams=[],posts=[],piers=[],caps=[],shades=[];const originalMetal=metal.color.clone(),originalGranite=granite.color.clone();
 for(let z=zmin;z<zmax;z+=1.4){const zz=Math.min(zmax,z+1.4),x=edgeX(z),xx=edgeX(zz),y=groundY(x,z),yy=groundY(xx,zz);for(const h of [.36,.54,.72,1.03])beams.push(matrixBeam([x,y+h,z],[xx,yy+h,zz]));posts.push(matrixBeam([x-.20,y+.12,z],[x,y+1.04,z]));}
 for(let z=zmin;z<zmax;z+=10.4){const x=edgeX(z),y=groundY(x,z);piers.push(new THREE.Matrix4().makeTranslation(x,y+.465,z));caps.push(new THREE.Matrix4().makeTranslation(x,y+.96,z));}
 for(const f of measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3)){
  const ground=groundY(f.x,f.z),y=ground+f.h,r=f.w/2,H=f.H;posts.push(matrixBeam([f.x,ground+.04,f.z],[f.x,y-H*.5,f.z]));
  const profile=[[0,-H*.50],[r*.55,-H*.50],[r*.67,-H*.38],[r*.88,-H*.08],[r,.32*H],[r*.93,.48*H],[0,.50*H]].map(([x,y])=>new THREE.Vector2(x,y));
  const shade=new THREE.Mesh(new THREE.LatheGeometry(profile,24),new THREE.ShaderMaterial({toneMapped:false,uniforms:{shadeMode:{value:0}},vertexShader:'varying vec2 uv0;void main(){uv0=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}',fragmentShader:'varying vec2 uv0;uniform float shadeMode;void main(){float t=smoothstep(0.,.14,uv0.y)*(1.-smoothstep(.9,1.,uv0.y));float rim=.8+.2*sin(uv0.x*6.28318);vec3 c=mix(vec3(.46,.37,.20),vec3(1.,.92,.58),t*rim);if(shadeMode==1.)c=mix(vec3(.24,.23,.21),vec3(.66,.65,.62),t*rim);if(shadeMode==2.)c=mix(vec3(.72,.52,.24),vec3(1.,.96,.69),t*rim);gl_FragColor=vec4(c,1.);}'}));
  shade.position.set(f.x,y,f.z);group.add(shade);shades.push(shade.material);
  for(const [dy,rr] of [[.49*H,r*.98],[-.49*H,r*.61]]){const q=new THREE.Mesh(new THREE.CylinderGeometry(rr,rr,.024,20),frame);q.position.set(f.x,y+dy,f.z);group.add(q)}
 }
 group.add(instances(new THREE.CylinderGeometry(.025,.025,1,8),metal,beams));
 group.add(instances(new THREE.CylinderGeometry(.045,.045,1,8),metal,posts));
 group.add(instances(new THREE.BoxGeometry(.50,.93,.50),granite,piers));
 group.add(instances(new THREE.BoxGeometry(.61,.065,.61),granite,caps));
 if(enableWall&&seawall){
  const P=[],UV=[],I=[];let i=0;
  for(let z=zmin;z<zmax;z+=1.5,i++){const zz=Math.min(zmax,z+1.5),x=edgeX(z)+.10,xx=edgeX(zz)+.10,y=groundY(x,z),yy=groundY(xx,zz);const a=P.length/3;P.push(x,y,z,xx,yy,zz,x+.20,-5.6,z,xx+.20,-5.6,zz);UV.push(z/7,1,zz/7,1,z/7,0,zz/7,0);I.push(a,a+2,a+1,a+1,a+2,a+3)}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);group.add(new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:seawall,side:THREE.DoubleSide,toneMapped:false,color:0x9e9d99})));
 }
 return {group,setLighting(mode,tint){metal.color.copy(originalMetal);granite.color.copy(originalGranite);if(mode==='day'){metal.color.setRGB(.16,.17,.17);granite.color.setRGB(.94,.94,.92)}else if(mode==='night'){metal.color.setRGB(.035,.038,.042);granite.color.setRGB(.30,.26,.22)}for(const m of shades)m.uniforms.shadeMode.value=mode==='day'?1:mode==='night'?2:0},stats:()=>({lamps:measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3).length,beamInstances:beams.length,postInstances:posts.length,pierInstances:piers.length}),dispose(){scene.remove(group);const mats=new Set(),geos=new Set();group.traverse(x=>{if(x.geometry)geos.add(x.geometry);if(x.material)mats.add(x.material)});geos.forEach(g=>g.dispose());mats.forEach(m=>m.dispose());for(const t of [stone,seawall])if(t){t.dispose();t.userData.bitmap?.close()}}};
}
