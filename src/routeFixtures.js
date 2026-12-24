// Shared route geometry. Lamp shade positions are triangulated; rail profile,
// plinths, wall and unobserved pieces remain measured/photo-guided estimates.
import * as THREE from 'three';
import {Line2} from 'three/addons/lines/Line2.js';
import {LineGeometry} from 'three/addons/lines/LineGeometry.js';
import {LineMaterial} from 'three/addons/lines/LineMaterial.js';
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
function baseEdgeX(z){
 const north=route.railNorthExtension?.nodes,south=route.railExtension?.nodes;
 if(north?.length&&z<north.at(-1).zM)return centerX(z)+Math.max(3.5,offsetAt(north,z));
 if(south?.length&&z>12)return centerX(z)+Math.max(3.5,offsetAt(south,z));
 const old=11.8+(z+63.9)*.045,n=route.rail.xAtZMinus64+route.rail.dxDz*(z+64),w=THREE.MathUtils.smoothstep(-z,58,72);return THREE.MathUtils.lerp(old,n,w);
}
// Optional localized measured rail profile, set before loading any scene geometry.
// With no profile, the old exact behavior and asset set are preserved.
let railDetail=null,railProfiles=[];
export function setRailDetail(meta){
 if(!meta){railDetail=null;railProfiles=[];return}
 const profiles=[meta,...(meta.segments??[]).map(x=>({...meta,...x,segments:undefined,bin:x.bin??null,bins:x.bins??[],piers:x.piers??[]}))];
 for(const q of profiles){const p=q.curve;
  if(!Array.isArray(p)||p.length<2||!p.every((r,i)=>r.length===2&&r.every(Number.isFinite)&&(i===0||p[i-1][0]<r[0])))throw Error('Invalid measured rail profile');
  if(!q.rangeZ?.every(Number.isFinite)||q.rangeZ[0]>=q.rangeZ[1])throw Error('Invalid measured rail range');
 }
 profiles.sort((a,b)=>a.rangeZ[0]-b.rangeZ[0]);
 for(let i=1;i<profiles.length;i++)if(profiles[i-1].rangeZ[1]+(profiles[i-1].blendM??1)>profiles[i].rangeZ[0]-(profiles[i].blendM??1))throw Error('Overlapping measured rail ranges');
 railDetail=meta;railProfiles=profiles;
}
function profileWeight(q,z){
 const [lo,hi]=q.rangeZ,b=q.blendM??1;
 return z<lo?THREE.MathUtils.smoothstep(z,lo-b,lo):z>hi?1-THREE.MathUtils.smoothstep(z,hi,hi+b):1;
}
function profileAt(z){return railProfiles.find(q=>profileWeight(q,z)>0)??null}
function railWeight(z){const q=profileAt(z);return q?profileWeight(q,z):0}
function measuredEdge(q,z){
 const p=q.curve;if(z<=p[0][0])return p[0][1];if(z>=p.at(-1)[0])return p.at(-1)[1];
 let lo=0,hi=p.length-1;while(hi-lo>1){const m=(lo+hi)>>1;if(p[m][0]<z)lo=m;else hi=m}
 return THREE.MathUtils.lerp(p[lo][1],p[hi][1],(z-p[lo][0])/(p[hi][0]-p[lo][0]));
}
export function edgeX(z){
 const prior=baseEdgeX(z),q=profileAt(z);return q?THREE.MathUtils.lerp(prior,measuredEdge(q,z),profileWeight(q,z)):prior;
}
export function clipRailGroundX(z,xmax){const w=railWeight(z);return w>0?THREE.MathUtils.lerp(xmax,Math.min(xmax,edgeX(z)+.035),w):xmax}
function railHeight(z){const q=profileAt(z);return q?THREE.MathUtils.lerp(1.035,q.heightM??1.035,profileWeight(q,z)):1.035}
function detailSpans(zmin,zmax){
 return railProfiles.map(q=>{const [lo,hi]=q.rangeZ,b=q.blendM??1;return {a:Math.max(zmin,lo-b),b:Math.min(zmax,hi+b),meta:q}}).filter(q=>q.b>q.a);
}
export function railCollisionX(z){
 let x=edgeX(z);if(!railDetail||railDetail.version<3)return x;
 const q=profileAt(z);if(!q)return x;
 for(const p of [...(q.piers??[]),...(q.bins??[]),...(q.bin?[q.bin]:[])]){
  const [cx,cz]=p.frontCenterXZ,t=p.tangentAngleRad??p.angleRad??0;
  const half=p.widthM*.5,reach=half*Math.abs(Math.cos(t))+(p.depthM??.0)*Math.abs(Math.sin(t))+.14;
  if(Math.abs(z-cz)<=reach)x=Math.min(x,cx+Math.tan(t)*THREE.MathUtils.clamp(z-cz,-half,half)-.05);
 }
 return x;
}
export const measuredLamps=[...lampData.fixtures,...farLampData.fixtures,...nextLampData.fixtures.filter(f=>f.centerWorldM[2]>112),...northLampData.fixtures,...fullLampData.fixtures].map(f=>({x:f.centerWorldM[0],z:f.centerWorldM[2],h:f.heightAboveFittedGroundM,w:THREE.MathUtils.clamp(f.diameterEstimateM*.76,.34,.68),H:THREE.MathUtils.clamp(f.luminousHeightEstimateM*.80,.44,.76)}));
function matrixBeam(A,B){
 const a=new THREE.Vector3(...A),b=new THREE.Vector3(...B),dir=b.clone().sub(a),q=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),dir.clone().normalize());
 return new THREE.Matrix4().compose(a.add(b).multiplyScalar(.5),q,new THREE.Vector3(1,dir.length(),1));
}
function instances(geometry,material,matrices){
 const mesh=new THREE.InstancedMesh(geometry,material,matrices.length);matrices.forEach((m,i)=>mesh.setMatrixAt(i,m));mesh.instanceMatrix.needsUpdate=true;return mesh;
}
// Swept rectangular/chamfered profile on the reconstructed rail curve.
// Each section is a physical mesh, not a camera-dependent photographic plane.
function sweepRail(group,zs,profile,material,{at,repeatM=.65}={}){
 if(zs.length<2)return;
 const P=[],UV=[],I=[],M=profile.length;let length=0,prev=null;
 for(let i=0;i<zs.length;i++){
  const z=zs[i],x=edgeX(z),dx=(edgeX(z+.02)-edgeX(z-.02))/.04,nx=1/Math.hypot(1,dx),nz=-dx*nx;
  if(prev)length+=Math.hypot(x-prev[0],z-prev[1]);prev=[x,z];
  for(let j=0;j<M;j++){const [off,h,v]=profile[j],xx=x+off*nx,zz=z+off*nz;
   P.push(xx,groundY(xx,zz)+(at?at(h,z):h),zz);UV.push(length/repeatM,v??j/(M-1));
  }
  if(i)for(let j=0;j<M-1;j++){const a=(i-1)*M+j,b=i*M+j;I.push(a,b,a+1,b,b+1,a+1)}
 }
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);g.computeVertexNormals();const mesh=new THREE.Mesh(g,material);group.add(mesh);
}
function sampleZ(a,b,spacing=.14){const n=Math.max(1,Math.ceil((b-a)/spacing));return Array.from({length:n+1},(_,i)=>THREE.MathUtils.lerp(a,b,i/n))}
function detailPierBounds(q){const [x,z]=q.frontCenterXZ,theta=q.tangentAngleRad,half=q.widthM*.5,dep=q.depthM;return [z-half*Math.abs(Math.cos(theta))-Math.max(0,dep*Math.sin(theta))-.015,z+half*Math.abs(Math.cos(theta))+Math.max(0,-dep*Math.sin(theta))+.015]}
function makeDetailedRail(group,span,frontTex,curbTex,binTex){
 const m=span.meta,lo=span.a,hi=span.b,curb=m.curbHeightM??.25,wide=m.curbWidthM??.28;
 const pierMat=new THREE.MeshBasicMaterial({map:frontTex,toneMapped:false,color:0xffffff}),stoneMat=new THREE.MeshBasicMaterial({map:curbTex,toneMapped:false,side:THREE.DoubleSide,color:0xffffff});
 const dark=new THREE.MeshBasicMaterial({color:new THREE.Color(.14,.16,.17),toneMapped:false,side:THREE.DoubleSide}),highlight=new THREE.MeshBasicMaterial({color:new THREE.Color(.44,.47,.48),toneMapped:false,side:THREE.DoubleSide}),wire=new THREE.MeshBasicMaterial({color:new THREE.Color(.32,.36,.37),toneMapped:false,side:THREE.DoubleSide});
 const aaWire=m.version>=2?new LineMaterial({color:new THREE.Color(.32,.36,.37),worldUnits:true,linewidth:.022,alphaToCoverage:true,transparent:true,opacity:.9,depthWrite:false,toneMapped:false}):null;
 const intervals=[];let start=lo;
 const measured=(m.piers??[]).filter(q=>q.frontCenterXZ[1]>=lo&&q.frontCenterXZ[1]<=hi).sort((a,b)=>a.frontCenterXZ[1]-b.frontCenterXZ[1]);
 for(const q of measured){
  const bb=detailPierBounds(q);if(bb[0]>start)intervals.push([start,bb[0]]);start=Math.max(start,bb[1]);
  const [x,z]=q.frontCenterXZ,t=q.tangentAngleRad,nx=Math.cos(t),nz=-Math.sin(t),y=groundY(x,z),cap=.055,h=q.heightM;
  const box=new THREE.Mesh(new THREE.BoxGeometry(q.depthM,h-cap,q.widthM),[stoneMat,pierMat,stoneMat,stoneMat,stoneMat,stoneMat]);box.rotation.y=t;box.position.set(x+nx*q.depthM/2,y+(h-cap)/2,z+nz*q.depthM/2);group.add(box);
  const capMesh=new THREE.Mesh(new THREE.BoxGeometry(q.depthM+.045,cap,q.widthM+.045),stoneMat);capMesh.rotation.y=t;capMesh.position.set(x+nx*q.depthM/2,y+h-cap/2,z+nz*q.depthM/2);group.add(capMesh);
  const foot=new THREE.Mesh(new THREE.BoxGeometry(.23,.028,.23),stoneMat);foot.rotation.y=t;foot.position.set(q.mountWorldM[0],q.mountWorldM[1]+.014,q.mountWorldM[2]);group.add(foot);
 }
 if(start<hi)intervals.push([start,hi]);
 for(const q of (binTex?[...(m.bin?[m.bin]:[]),...(m.bins??[])]:[])){
  const [x,z]=q.frontCenterXZ,t=q.angleRad,nx=Math.cos(t),nz=-Math.sin(t),y=groundY(x,z),base=Math.max(y+.03,q.baseY),h=q.frontHeightM;
  const binMat=new THREE.MeshBasicMaterial({color:new THREE.Color(.026,.028,.03),toneMapped:false}),faceMat=new THREE.MeshBasicMaterial({map:binTex,color:0xffffff,toneMapped:false});
  const box=new THREE.Mesh(new THREE.BoxGeometry(q.depthM,h,q.widthM),[binMat,faceMat,binMat,binMat,binMat,binMat]);box.rotation.y=t;box.position.set(x+nx*q.depthM/2,base+h/2,z+nz*q.depthM/2);group.add(box);
  if(base>y+.025){const plinth=new THREE.Mesh(new THREE.BoxGeometry(q.depthM*.85,base-y,q.widthM*.95),binMat);plinth.rotation.y=t;plinth.position.set(x+nx*q.depthM/2,y+(base-y)/2,z+nz*q.depthM/2);group.add(plinth)}
  const lidP=[],lidI=[0,2,1,1,2,3,0,1,4,1,5,4,2,6,3,3,6,7,0,4,2,2,4,6,1,3,5,3,7,5];
  for(const [dx,dy,dz] of [[0,0,-1],[0,0,1],[1,q.lidRiseM,-1],[1,q.lidRiseM,1],[0,-.02,-1],[0,-.02,1],[1,-.02,-1],[1,-.02,1]])lidP.push(dx*q.depthM,dy,dz*q.widthM/2);
  const lg=new THREE.BufferGeometry();lg.setAttribute('position',new THREE.Float32BufferAttribute(lidP,3));lg.setIndex(lidI);lg.computeVertexNormals();const lid=new THREE.Mesh(lg,binMat);lid.position.set(x,base+h,z);lid.rotation.y=t;group.add(lid);
 }

 // Actual low stone curb sits inward of the slanted steel supports.
 const zs=sampleZ(lo,hi);
 sweepRail(group,zs,[[-wide,0,0],[-wide,curb,1],[.04,curb,1],[.04,0,0]],stoneMat,{repeatM:.65});
 // Stone joints at regular observed approximate intervals, a very thin dark strip.
 const jointMats=[];for(let z=lo+.42;z<hi;z+=.68){
  const d=(edgeX(z+.02)-edgeX(z-.02))/.04,theta=Math.atan(d),x=edgeX(z)-wide+.003,y=groundY(x,z);
  const M=new THREE.Matrix4().compose(new THREE.Vector3(x,y+curb/2,z),new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0,1,0),theta),new THREE.Vector3(1,1,1));jointMats.push(M)
 }
 group.add(instances(new THREE.BoxGeometry(.007,curb,.009),dark,jointMats));
 let postCount=0,wires=0;const support=[];
 for(const [a,b] of intervals){
  if(b-a<.035)continue;const zz=sampleZ(a,b);
  // Main dark handrail and a separate narrow upper glint, continuous around curves.
  sweepRail(group,zz,[[-.048,-.035,0],[-.048,.014,.2],[-.027,.036,.4],[.027,.036,.6],[.048,.014,.8],[.048,-.035,1],[-.048,-.035,0]],dark,{at:(h,z)=>railHeight(z)+h});
  sweepRail(group,zz,[[-.025,.037,0],[.025,.037,1]],highlight,{at:(h,z)=>railHeight(z)+h});
  // Eight narrow horizontal wires between the leaning uprights.
  const count=m.wireCount??8,lean=m.postLeanM??.23;
  for(let k=0;k<count;k++){
   const t=(k+1)/(count+1),off=-(1-t)*lean;
   if(aaWire){const P=[];for(const z of zz){const d=(edgeX(z+.02)-edgeX(z-.02))/.04,nx=1/Math.hypot(1,d),nz=-d*nx,x=edgeX(z)+off*nx,z0=z+off*nz;P.push(x,groundY(x,z0)+curb+(railHeight(z)-curb-.07)*t,z0)}
    const lg=new LineGeometry();lg.setPositions(P);const line=new Line2(lg,aaWire);line.frustumCulled=false;line.renderOrder=1;group.add(line);
   }else{const pp=[];for(let j=0;j<=8;j++){const ang=j*Math.PI/4;pp.push([off+.008*Math.cos(ang),.008*Math.sin(ang),j/8])}
    sweepRail(group,zz,pp,wire,{at:(h,z)=>curb+(railHeight(z)-curb-.07)*t+h});}wires++;
  }
  const n=Math.max(1,Math.ceil((b-a)/(m.postPitchM??1.05)));
  for(let k=0;k<=n;k++){const z=THREE.MathUtils.lerp(a+.035,b-.035,k/n),x=edgeX(z),d=(edgeX(z+.02)-edgeX(z-.02))/.04,nx=1/Math.hypot(1,d),nz=-d*nx,xx=x-lean*nx,zz=z-lean*nz;
   support.push(matrixBeam([xx,groundY(xx,zz)+curb,zz],[x,groundY(x,z)+railHeight(z)-.015,z]));postCount++;
  }
 }
 group.add(instances(new THREE.BoxGeometry(.065,1,.045),dark,support));
 return {stats:{measuredRailM:hi-lo,measuredPiers:measured.filter(q=>!q.estimated).length,estimatedPiers:measured.filter(q=>q.estimated).length,supportedRailM:m.supportedRailM??(hi-lo),detailedPosts:postCount,detailedWireSpans:wires},setLighting(mode){
  pierMat.color.setRGB(...(mode==='night'?[.42,.39,.34]:mode==='day'?[1.20,1.20,1.18]:[1,1,1]));
  stoneMat.color.copy(pierMat.color);dark.color.setRGB(...(mode==='night'?[.028,.030,.032]:mode==='day'?[.14,.16,.17]:[.14,.16,.17]));
  highlight.color.setRGB(...(mode==='night'?[.14,.16,.18]:mode==='day'?[.57,.60,.61]:[.44,.47,.48]));wire.color.setRGB(...(mode==='night'?[.09,.10,.11]:mode==='day'?[.39,.42,.44]:[.32,.36,.37]));if(aaWire)aaWire.color.copy(wire.color);
 }};
}
export function createRouteFixtures({scene,origin,stone,seawall,railFront=null,railCurb=null,railBin=null,benchDetail=null,benchTop=null,benchFront=null,zmin=routeZ[0],zmax=routeZ[1],enableWall=true}){
 const group=new THREE.Group();group.position.copy(origin).multiplyScalar(-1);scene.add(group);
 const metal=new THREE.MeshBasicMaterial({color:0x3a3c3c,toneMapped:false}),granite=new THREE.MeshBasicMaterial({map:stone,color:0xdbdbd8,toneMapped:false}),frame=new THREE.MeshBasicMaterial({color:0x514c43,toneMapped:false});
 const benchGroup=new THREE.Group();group.add(benchGroup);
 if(benchDetail&&benchTop&&benchFront){
  const c=benchDetail.corners;
  if(c?.length!==6||!c.every(p=>p.length===3&&p.every(Number.isFinite)))throw Error('Invalid bench corners');
  const [a,b,d,e,f,g]=c, bottom=p=>[p[0],groundY(p[0],p[2]),p[2]],h=bottom(a),i=bottom(b);
  const material=(map,color)=>new THREE.MeshBasicMaterial({map,color,side:THREE.DoubleSide,toneMapped:false});
  const top=material(benchTop,0xffffff),front=material(benchFront,0xffffff),side=material(null,0x424045);
  const quad=(corners,m)=>{const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(corners.flat(),3));geo.setAttribute('uv',new THREE.Float32BufferAttribute([0,1,1,1,1,0,0,0],2));geo.setIndex([0,1,2,0,2,3]);geo.computeVertexNormals();benchGroup.add(new THREE.Mesh(geo,m));};
  quad([a,b,d,e],top);quad([e,d,f,g],front);quad([a,e,g,h],side);quad([d,b,i,f],side);quad([b,a,h,i],side);
 }
 const beams=[],topBeams=[],posts=[],lampPosts=[],piers=[],caps=[],shades=[],halos=[];const originalMetal=metal.color.clone(),originalGranite=granite.color.clone();
 const spans=detailSpans(zmin,zmax);
 for(let z=zmin;z<zmax;z+=1.4){const zz=Math.min(zmax,z+1.4);let parts=[[z,zz]];
  for(const s of spans)parts=parts.flatMap(([a,b])=>b<=s.a||a>=s.b?[[a,b]]:[[a,Math.min(b,s.a)],[Math.max(a,s.b),b]].filter(([x,y])=>y>x));

  for(const [a,b] of parts){if(b<=a)continue;const x=edgeX(a),xx=edgeX(b),y=groundY(x,a),yy=groundY(xx,b);for(const h of [.36,.54,.72])beams.push(matrixBeam([x,y+h,a],[xx,yy+h,b]));topBeams.push(matrixBeam([x,y+1.035,a],[xx,yy+1.035,b]));if(Math.abs(a-z)<1e-5)posts.push(matrixBeam([x-.20,y+.12,a],[x,y+1.04,a]));}
 }
 for(let z=zmin;z<zmax;z+=10.4){if(spans.some(s=>z>=s.a&&z<=s.b))continue;const x=edgeX(z),y=groundY(x,z);piers.push(new THREE.Matrix4().makeTranslation(x,y+.465,z));caps.push(new THREE.Matrix4().makeTranslation(x,y+.96,z));}
 // Shade geometry and light behavior guided by the actual capture: tapered
 // glass, charcoal metal collar/cap, hot center and dark grazing-angle rim.
 const haloCanvas=document.createElement('canvas');haloCanvas.width=haloCanvas.height=64;const hc=haloCanvas.getContext('2d'),hg=hc.createRadialGradient(32,32,0,32,32,32);hg.addColorStop(0,'rgba(255,228,167,0.42)');hg.addColorStop(.24,'rgba(255,216,130,0.18)');hg.addColorStop(.60,'rgba(255,204,115,0.045)');hg.addColorStop(1,'rgba(255,200,110,0)');hc.fillStyle=hg;hc.fillRect(0,0,64,64);const haloTex=new THREE.CanvasTexture(haloCanvas);haloTex.colorSpace=THREE.NoColorSpace;const haloMat=new THREE.SpriteMaterial({map:haloTex,transparent:true,depthTest:true,depthWrite:false,blending:THREE.AdditiveBlending,toneMapped:false,opacity:.32});
 for(const initial of measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3)){
  const pier=spans.flatMap(s=>s.meta.piers??[]).find(q=>Math.abs(q.shadeAnchorZ-initial.z)<.35)??null;
  const f=pier?.shadeWorldM?{...initial,x:pier.shadeWorldM[0],z:pier.shadeWorldM[2]}:initial;
  const ground=groundY(f.x,f.z),y=pier?.shadeWorldM?.[1]??(ground+f.h-.085),r=.195,H=.56;
  const mount=pier?pier.mountWorldM:[f.x,ground+.04,f.z];
  lampPosts.push(matrixBeam([mount[0],mount[1]+(pier ? .03 : 0),mount[2]],[f.x,y-H*.5-.13,f.z]));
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
 const details=railFront&&railCurb?spans.map(s=>makeDetailedRail(group,s,railFront,railCurb,railBin)):[];
 const detailStats=details.reduce((a,b)=>{for(const [k,v] of Object.entries(b.stats))a[k]=(a[k]??0)+v;return a},{});
 if(enableWall&&seawall){
  const P=[],UV=[],I=[];let i=0;
  for(let z=zmin;z<zmax;z+=1.5,i++){const zz=Math.min(zmax,z+1.5),n=spans.some(s=>zz>=s.a&&z<=s.b)?Math.max(1,Math.ceil((zz-z)/.15)):1;
   for(let j=0;j<n;j++){const a0=THREE.MathUtils.lerp(z,zz,j/n),b0=THREE.MathUtils.lerp(z,zz,(j+1)/n),x=edgeX(a0)+.10,xx=edgeX(b0)+.10,y=groundY(x,a0),yy=groundY(xx,b0);const a=P.length/3;P.push(x,y,a0,xx,yy,b0,x+.20,-5.6,a0,xx+.20,-5.6,b0);UV.push(a0/7,1,b0/7,1,a0/7,0,b0/7,0);I.push(a,a+2,a+1,a+1,a+2,a+3)}
  }
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);group.add(new THREE.Mesh(g,new THREE.MeshBasicMaterial({map:seawall,side:THREE.DoubleSide,toneMapped:false,color:0x9e9d99})));
 }
 return {group,setLighting(mode,tint){benchGroup.visible=!!benchDetail&&(benchDetail.modes??['dusk']).includes(mode);details.forEach(d=>d.setLighting(mode));metal.color.copy(originalMetal);granite.color.copy(originalGranite);if(mode==='day'){metal.color.setRGB(.16,.17,.17);granite.color.setRGB(.94,.94,.92)}else if(mode==='night'){metal.color.setRGB(.035,.038,.042);granite.color.setRGB(.30,.26,.22)}for(const m of shades)m.uniforms.shadeMode.value=mode==='day'?1:mode==='night'?2:0;haloMat.opacity=mode==='night'?.72:mode==='day'?0:.24;for(const h of halos)h.visible=mode!=='day'},stats:()=>({lamps:measuredLamps.filter(f=>f.z>=zmin-3&&f.z<=zmax+3).length,beamInstances:beams.length+topBeams.length,postInstances:posts.length+lampPosts.length,pierInstances:piers.length,measuredBenches:benchGroup.visible&&benchGroup.children.length?1:0,...detailStats}),dispose(){scene.remove(group);const mats=new Set(),geos=new Set();group.traverse(x=>{if(x.geometry)geos.add(x.geometry);if(x.material)mats.add(x.material)});geos.forEach(g=>g.dispose());mats.forEach(m=>m.dispose());haloTex.dispose();for(const t of [stone,seawall,railFront,railCurb,railBin,benchTop,benchFront])if(t){t.dispose();t.userData.bitmap?.close()}}};
}
