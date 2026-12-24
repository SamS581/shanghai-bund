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
 const beams=[],topBeams=[],posts=[],lampPosts=[],piers=[],caps=[],shades=[],halos=[];const originalMetal=metal.color.clone(),originalGranite=granite.color.clone();
 for(let z=zmin;z<zmax;z+=1.4){const zz=Math.min(zmax,z+1.4),x=edgeX(z),xx=edgeX(zz),y=groundY(x,z),yy=groundY(xx,zz);for(const h of [.36,.54,.72])beams.push(matrixBeam([x,y+h,z],[xx,yy+h,zz]));topBeams.push(matrixBeam([x,y+1.035,z],[xx,yy+1.035,zz]));posts.push(matrixBeam([x-.20,y+.12,z],[x,y+1.04,z]));}
 for(let z=zmin;z<zmax;z+=10.4){const x=edgeX(z),y=groundY(x,z);piers.push(new THREE.Matrix4().makeTranslation(x,y+.465,z));caps.push(new THREE.Matrix4().makeTranslation(x,y+.96,z));}
 // Shade geometry and light behavior guided by the actual capture: tapered
 // glass, charcoal metal collar/cap, hot center and dark grazing-angle rim.
 const haloCanvas=document.createElement('canvas');haloCanvas.width=haloCanvas.height=64;const hc=haloCanvas.getContext('2d'),hg=hc.createRadialGradient(32,32,0,32,32,32);hg.addColorStop(0,'rgba(255,228,167,0.42)');hg.addColorStop(.24,'rgba(255,216,130,0.18)');hg.addColorStop(.60,'rgba(255,204,115,0.045)');hg.addColorStop(1,'rgba(255,200,110,0)');hc.fillStyle=hg;hc.fillRect(0,0,64,64);const haloTex=new THREE.CanvasTexture(haloCanvas);haloTex.colorSpace=THREE.NoColorSpace;const haloMat=new THREE.SpriteMaterial({map:haloTex,transparent:true,depthTest:true,depthWrite:false,blending:THREE.AdditiveBlending,toneMapped:false,opacity:.32});
 for(const f of measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3)){
  const ground=groundY(f.x,f.z),y=ground+f.h-.085,r=.195,H=.56;lampPosts.push(matrixBeam([f.x,ground+.04,f.z],[f.x,y-H*.5-.13,f.z]));
  const profile=[[0,-H*.5],[r*.53,-H*.5],[r*.64,-H*.42],[r*.77,-H*.26],[r*.89,-H*.03],[r,.27*H],[r*.97,.47*H],[r*.90,.50*H],[0,.50*H]].map(([x,y])=>new THREE.Vector2(x,y));
  const shade=new THREE.Mesh(new THREE.LatheGeometry(profile,40),new THREE.ShaderMaterial({toneMapped:false,uniforms:{shadeMode:{value:0}},vertexShader:'varying vec2 uv0;varying vec3 viewN,viewP;void main(){uv0=uv;viewN=normalize(normalMatrix*normal);vec4 p=modelViewMatrix*vec4(position,1.);viewP=p.xyz;gl_Position=projectionMatrix*p;}',fragmentShader:'varying vec2 uv0;varying vec3 viewN,viewP;uniform float shadeMode;void main(){float v=uv0.y;float face=abs(dot(normalize(viewN),normalize(-viewP)));float glass=smoothstep(.02,.075,v)*(1.-smoothstep(.93,.99,v));float blue=mix(.74,.99,smoothstep(.27,.71,v));blue=max(blue,.80*(1.-smoothstep(.04,.23,v)));float rim=.45+.55*smoothstep(.015,.29,face);vec3 metal=vec3(.22,.20,.15);vec3 sourceGlass=vec3(.994,.998,blue);vec3 c=mix(metal,sourceGlass,glass*rim);if(shadeMode==1.)c=mix(vec3(.13,.14,.14),vec3(.69,.72,.73)*(.75+.25*face),glass);if(shadeMode==2.)c=mix(metal,sourceGlass,glass*rim);gl_FragColor=vec4(c,1.);}'}));
  shade.position.set(f.x,y,f.z);group.add(shade);shades.push(shade.material);const halo=new THREE.Sprite(haloMat);halo.position.set(f.x,y+.02,f.z);halo.scale.set(.97,.96,1);group.add(halo);halos.push(halo);
  // The actual head has a charcoal dome and a narrow flared lower collar.
  const domeProfile=[[r*.98,H*.5],[r*.96,H*.5+.025],[r*.83,H*.5+.075],[r*.55,H*.5+.11],[r*.20,H*.5+.13],[0,H*.5+.138]].map(([a,b])=>new THREE.Vector2(a,b));
  const dome=new THREE.Mesh(new THREE.LatheGeometry(domeProfile,40),frame);dome.position.set(f.x,y,f.z);group.add(dome);
  const collar=new THREE.Mesh(new THREE.CylinderGeometry(r*.57,.033,.15,32),frame);collar.position.set(f.x,y-H*.5-.074,f.z);group.add(collar);
  for(const [dy,rr] of [[.49*H,r*.98],[-.49*H,r*.56]]){const q=new THREE.Mesh(new THREE.CylinderGeometry(rr,rr,.012,32),frame);q.position.set(f.x,y+dy,f.z);group.add(q)}
 }
 group.add(instances(new THREE.CylinderGeometry(.020,.020,1,10),metal,beams));group.add(instances(new THREE.BoxGeometry(.095,1,.052),metal,topBeams));
 group.add(instances(new THREE.CylinderGeometry(.045,.045,1,8),metal,posts));group.add(instances(new THREE.CylinderGeometry(.030,.034,1,16),metal,lampPosts));
 group.add(instances(new THREE.BoxGeometry(.50,.93,.50),granite,piers));
 group.add(instances(new THREE.BoxGeometry(.61,.065,.61),granite,caps));
 if(enableWall&&seawall){
  const P=[],UV=[],I=[];let i=0;
  for(let z=zmin;z<zmax;z+=1.5,i++){const zz=Math.min(zmax,z+1.5),x=edgeX(z)+.10,xx=edgeX(zz)+.10,y=groundY(x,z),yy=groundY(xx,zz);const a=P.length/3;P.push(x,y,z,xx,yy,zz,x+.20,-5.6,z,xx+.20,-5.6,zz);UV.push(z/7,1,zz/7,1,z/7,0,zz/7,0);I.push(a,a+2,a+1,a+1,a+2,a+3)}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);group.add(new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:seawall,side:THREE.DoubleSide,toneMapped:false,color:0x9e9d99})));
 }
 return {group,setLighting(mode,tint){metal.color.copy(originalMetal);granite.color.copy(originalGranite);if(mode==='day'){metal.color.setRGB(.16,.17,.17);granite.color.setRGB(.94,.94,.92)}else if(mode==='night'){metal.color.setRGB(.035,.038,.042);granite.color.setRGB(.30,.26,.22)}for(const m of shades)m.uniforms.shadeMode.value=mode==='day'?1:mode==='night'?2:0;haloMat.opacity=mode==='night'?.72:mode==='day'?0:.24;for(const h of halos)h.visible=mode!=='day'},stats:()=>({lamps:measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3).length,beamInstances:beams.length+topBeams.length,postInstances:posts.length+lampPosts.length,pierInstances:piers.length}),dispose(){scene.remove(group);const mats=new Set(),geos=new Set();group.traverse(x=>{if(x.geometry)geos.add(x.geometry);if(x.material)mats.add(x.material)});geos.forEach(g=>g.dispose());mats.forEach(m=>m.dispose());haloTex.dispose();for(const t of [stone,seawall])if(t){t.dispose();t.userData.bitmap?.close()}}};
}
