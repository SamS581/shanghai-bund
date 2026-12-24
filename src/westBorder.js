// Source-supported approximation of the western planted/stone boundary.
// The lower terrace is an explicitly estimated backing surface: it removes
// the impossible sky gaps below the buildings without replacing their scans.
import * as THREE from 'three';
import {centerX,groundY} from './routeFixtures.js';
export function createWestBorder({scene,origin,profile,stone,hedgeFace=null,hedgeTop=null,lowerStreet=null}){
 const group=new THREE.Group();group.position.copy(origin).multiplyScalar(-1);scene.add(group);
 const groundMat=new THREE.MeshBasicMaterial({color:0x4b4945,side:THREE.DoubleSide,toneMapped:false});const seatMat=new THREE.MeshBasicMaterial({map:stone,color:0x86827e,side:THREE.DoubleSide,toneMapped:false});const hedgeMat=new THREE.MeshBasicMaterial({map:hedgeFace,color:hedgeFace?0xffffff:0x222b1a,side:THREE.DoubleSide,toneMapped:false});const hedgeTopMat=new THREE.MeshBasicMaterial({map:hedgeTop,color:hedgeTop?0xffffff:0x222b1a,side:THREE.DoubleSide,toneMapped:false});
 const nodes=profile.nodes;const lowerRows=[];const lowerMeta=profile.lowerStreetAtlas;
 const geo=(rows,mat,textureScale=null)=>{const P=[],UV=[],I=[];for(const row of rows){const a=P.length/3;for(const v of row)P.push(...v);if(textureScale){const u0=row[0][2]/textureScale[0],u1=row[1][2]/textureScale[0],v1=Math.hypot(row[2][0]-row[0][0],row[2][1]-row[0][1])/textureScale[1];UV.push(u0,0,u1,0,u0,v1,u1,v1)}else UV.push(0,0,1,0,0,1,1,1);I.push(a,a+2,a+1,a+1,a+2,a+3)}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);const mesh=new THREE.Mesh(g,mat);group.add(mesh);return mesh};
 const terrain=[],retaining=[],seat=[],top=[],hedge=[],hedgetop=[];
 for(let i=1;i<nodes.length;i++){const a=nodes[i-1],b=nodes[i];if(b.zM-a.zM>12)continue;
 const row=q=>{let z=q.zM,x=centerX(z)+q.smoothOffsetM-.45,y=groundY(x,z),h=Math.max(.45,Math.min(1.1,q.smoothTopHeightM)),drop=q.smoothDropM;return {z,x,y,h,drop}};
 const A=row(a),B=row(b),v=(r,dx,dy)=>[r.x+dx,r.y+dy,r.z];
 // Put geometry slightly behind the observed vegetation to preserve real detail.
 terrain.push([v(A,-1.65,-A.drop-.18),v(B,-1.65,-B.drop-.18),v(A,-50,-A.drop-.18),v(B,-50,-B.drop-.18)]);if(lowerStreet&&lowerMeta){const p=(r,dx)=>[r.x+dx,groundY(r.x+dx,r.z)-r.drop-.165,r.z];lowerRows.push([p(A,-1.65),p(B,-1.65),p(A,lowerMeta.offsetRangeM[0]),p(B,lowerMeta.offsetRangeM[0])]);}
 retaining.push([v(A,-1.65,-A.drop-.18),v(B,-1.65,-B.drop-.18),v(A,-1.65,-.08),v(B,-1.65,-.08)]);
 seat.push([v(A,.12,-.03),v(B,.12,-.03),v(A,.12,.37),v(B,.12,.37)]);
 top.push([v(A,.12,.37),v(B,.12,.37),v(A,-.45,.37),v(B,-.45,.37)]);
 hedge.push([v(A,-.28,.28),v(B,-.28,.28),v(A,-.28,A.h-.12),v(B,-.28,B.h-.12)]);
 hedgetop.push([v(A,-.28,A.h-.12),v(B,-.28,B.h-.12),v(A,-1.6,A.h-.14),v(B,-1.6,B.h-.14)]);
 }
 geo(terrain,groundMat);
 const lowerMat=lowerStreet?new THREE.MeshBasicMaterial({map:lowerStreet,color:0xffffff,side:THREE.DoubleSide,alphaTest:.7,toneMapped:false,depthWrite:true,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1}):null;let lowerMesh=null;
 if(lowerMat&&lowerRows.length){const P=[],UV=[],I=[];const [z0,z1]=lowerMeta.zRangeM,[dx0,dx1]=lowerMeta.offsetRangeM;for(const row of lowerRows){const n=P.length/3;for(let i=0;i<row.length;i++){const p=row[i];P.push(...p);const dx=i<2?-1.65:dx0;UV.push((dx-dx0)/(dx1-dx0),1-(p[2]-z0)/(z1-z0));}I.push(n,n+2,n+1,n+1,n+2,n+3)}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);lowerMesh=new THREE.Mesh(g,lowerMat);lowerMesh.renderOrder=-2;lowerMesh.visible=lowerMeta.default===true;group.add(lowerMesh);}
 geo(retaining,seatMat);geo(seat,seatMat);geo(top,seatMat);geo(hedge,hedgeMat,hedgeFace?[2.1,.55]:null);geo(hedgetop,hedgeTopMat,hedgeTop?[2.1,.65]:null);
 return {group,setMode(mode){const day=mode==='day',night=mode==='night';if(lowerMat)lowerMat.color.setRGB(day?1.12:night?.25:1,day?1.12:night?.22:1,day?1.12:night?.18:1);groundMat.color.setRGB(day?.39:night?.09:.27,day?.38:night?.085:.26,day?.34:night?.075:.24);seatMat.color.setRGB(day?.75:night?.20:.53,day?.73:night?.17:.51,day?.69:night?.14:.49);if(hedgeFace){hedgeMat.color.setScalar(day?3.0:night?.24:1);hedgeTopMat.color.setScalar(day?2.3:night?.20:1)}else{hedgeMat.color.setRGB(day?.18:night?.035:.11,day?.24:night?.045:.15,day?.12:night?.022:.07);hedgeTopMat.color.copy(hedgeMat.color)}},setEnabled(v){group.visible=!!v},setLowerStreet(v){if(lowerMesh)lowerMesh.visible=!!v},stats:()=>({sections:terrain.length,visible:group.visible,photographicFoliage:!!hedgeFace,lowerStreet:!!lowerMesh?.visible}),dispose(){scene.remove(group);group.traverse(o=>o.geometry?.dispose());[groundMat,seatMat,hedgeMat,hedgeTopMat,lowerMat].filter(Boolean).forEach(m=>m.dispose());[stone,hedgeFace,hedgeTop,lowerStreet].filter(Boolean).forEach(t=>{t.dispose();t.userData.bitmap?.close()})}}
}
