// OSM-derived context outside the captured 490 m walking interval.
// Heights, rail continuation and materials are explicitly inferred.
// Navigation/collision limits remain unchanged; this is visible background only.
import * as THREE from 'three';
import promenade from '../data/promenade-osm.json';
import river from '../data/bund-osm.json';
import {routeZ,groundY,edgeX,centerX} from './routeFixtures.js';
const rows=promenade.rows,bankRows=river.shoreline;
const domain=[rows[0][0],rows.at(-1)[0]];
function interp(table,z,k){let i=0;while(i<table.length-2&&table[i+1][0]<z)i++;let a=table[i],b=table[i+1];return THREE.MathUtils.lerp(a[k],b[k],THREE.MathUtils.clamp((z-a[0])/(b[0]-a[0]),0,1))}
export function contextEdge(z){
 if(z>=routeZ[0]&&z<=routeZ[1])return edgeX(z);
 const e=z<routeZ[0]?routeZ[0]:routeZ[1],delta=edgeX(e)-interp(rows,e,4),d=Math.abs(z-e),t=THREE.MathUtils.smoothstep(d,0,60);
 const osm=interp(rows,z,4);if(z>=domain[0]&&z<=domain[1])return osm+delta*(1-t);
 const end=z<domain[0]?domain[0]:domain[1];
 return interp(bankRows,z,1)+(interp(rows,end,4)-interp(bankRows,end,1))*Math.max(0,1-Math.abs(z-end)/100);
}
function contextY(x,z){const cl=THREE.MathUtils.clamp(z,...routeZ);return groundY(x,cl)}
export function createRouteContext({scene,origin,stone,wall,atlas=[],walkwayFill=null}) {
 const group=new THREE.Group();group.position.copy(origin).multiplyScalar(-1);scene.add(group);
 const landMat=new THREE.MeshBasicMaterial({color:0x494747,side:THREE.DoubleSide,toneMapped:false});
 const topMat=new THREE.MeshBasicMaterial({map:stone,color:0x99938b,side:THREE.DoubleSide,toneMapped:false});
 const walkwayMat=new THREE.MeshBasicMaterial({map:stone,color:0x9c9994,side:THREE.DoubleSide,toneMapped:false});
 const atlasMaterials=atlas.map(q=>new THREE.MeshBasicMaterial({map:q.texture,color:0xffffff,side:THREE.DoubleSide,toneMapped:false}));
 const wallMat=new THREE.MeshBasicMaterial({map:wall,color:0x85817b,side:THREE.DoubleSide,toneMapped:false});
 const railMat=new THREE.MeshBasicMaterial({color:0x404343,toneMapped:false});
 function geo(name,rows,mat,bounds=null){const P=[],UV=[],I=[];for(const row of rows){const a=P.length/3;for(const q of row){P.push(q[0],q[1],q[2]);bounds?UV.push(THREE.MathUtils.clamp((q[0]-bounds[0])/(bounds[2]-bounds[0]),0,1),1-THREE.MathUtils.clamp((q[2]-bounds[1])/(bounds[3]-bounds[1]),0,1)):UV.push(q[0]/1.3,q[2]/1.3)}I.push(a,a+2,a+1,a+1,a+2,a+3)}const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(P,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));g.setIndex(I);const mesh=new THREE.Mesh(g,mat);mesh.name=name;group.add(mesh)}
 const land=[],top=[],seawall=[],border=[],posts=[],rails=[];
 function beam(a,b,r){const A=new THREE.Vector3(...a),B=new THREE.Vector3(...b),d=B.clone().sub(A),q=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,1,0),d.clone().normalize());return new THREE.Matrix4().compose(A.add(B).multiplyScalar(.5),q,new THREE.Vector3(r,d.length(),r))}
 for(let z=-720;z<720;z+=4){const zz=z+4,e=contextEdge(z),ee=contextEdge(zz);land.push([[e,-5.61,z],[ee,-5.61,zz],[-1200,-5.61,z],[-1200,-5.61,zz]])}
 // Preserve the captured floor; add only outside its fallback bounds.
 const bounds=[-208,302.075];
 for(const [lo,hi] of [[domain[0],bounds[0]],[bounds[1],domain[1]]]) for(let z=lo;z<hi;z+=2){const zz=Math.min(hi,z+2),e=contextEdge(z),ee=contextEdge(zz);const w=Math.min(e-3,interp(rows,z,3)),ww=Math.min(ee-3,interp(rows,zz,3)),y=contextY(e,z)-.03,yy=contextY(ee,zz)-.03;
  top.push([[w,contextY(w,z)-.03,z],[ww,contextY(ww,zz)-.03,zz],[e,y,z],[ee,yy,zz]]);
  seawall.push([[e,y,z],[ee,yy,zz],[e+.1,-5.61,z],[ee+.1,-5.61,zz]]);
  border.push([[w,contextY(w,z)-.03,z],[ww,contextY(ww,zz)-.03,zz],[w-8,contextY(w,z)-1.4,z],[ww-8,contextY(ww,zz)-1.4,zz]]);
  for(const h of [.35,.54,.73,1.02])rails.push(beam([e,y+h,z],[ee,yy+h,zz],h===1.02?.05:.019));
  posts.push(beam([e-.14,y,z],[e,y+1.03,z],.04));
 }
 // The fixture mesh ends at the first/last capture, but the fallback
 // terrain ends several metres farther away. Bridge these non-walkable seam
 // intervals explicitly, so the shoreline and rails never end abruptly.
 const seamBands=[[bounds[0],routeZ[0]],[routeZ[1],bounds[1]]];let seamSegments=0;
 for(const [lo,hi] of seamBands)for(let z=lo;z<hi;z+=1.4){const zz=Math.min(hi,z+1.4),e=contextEdge(z),ee=contextEdge(zz),y=contextY(e,z)-.03,yy=contextY(ee,zz)-.03;
  seawall.push([[e,y,z],[ee,yy,zz],[e+.1,-5.61,z],[ee+.1,-5.61,zz]]);
  for(const h of [.35,.54,.73,1.02])rails.push(beam([e,y+h,z],[ee,yy+h,zz],h===1.02?.05:.019));
  posts.push(beam([e-.14,y,z],[e,y+1.03,z],.04));seamSegments++;
 }
 geo('inferred-west-land',land,landMat);
 const infill=[];
 if(walkwayFill?.nodes?.length){
  const nn=walkwayFill.nodes.map(q=>[q.zM,q.smoothOffsetM]);
  const west=z=>Math.min(edgeX(z)-4,centerX(z)+interp(nn,z,1)-.65);
  for(let z=bounds[0];z<bounds[1];z+=1){const zz=Math.min(bounds[1],z+1),x=west(z),xx=west(zz),e=contextEdge(z),ee=contextEdge(zz);
   infill.push([[x,groundY(x,z)-.065,z],[xx,groundY(xx,zz)-.065,zz],[e,contextY(e,z)-.065,z],[ee,contextY(ee,zz)-.065,zz]]);
  }
  geo('inferred-unobserved-pavement-backing',infill,walkwayMat);
 }if(atlas.length){for(let i=0;i<atlas.length;i++){const a=atlas[i],segment=top.filter(r=>a.direction==='north'?r[0][2]<bounds[0]:r[0][2]>=bounds[1]);geo('osm-context-promenade-'+a.direction,segment,atlasMaterials[i],a.boundsXZ)}}else geo('osm-context-promenade',top,topMat);geo('inferred-seawall',seawall,wallMat);geo('inferred-lower-terrace',border,landMat);
 for(const list of [rails,posts]){const m=new THREE.InstancedMesh(new THREE.CylinderGeometry(1,1,1,8),railMat,list.length);list.forEach((a,i)=>m.setMatrixAt(i,a));group.add(m)}
 return {setMode(mode){const day=mode==='day',night=mode==='night';landMat.color.setRGB(day?.38:night?.055:.22,day?.38:night?.052:.21,day?.35:night?.049:.19);topMat.color.setRGB(day?.78:night?.21:.58,day?.77:night?.19:.56,day?.74:night?.15:.53);walkwayMat.color.setRGB(day?.82:night?.23:.60,day?.81:night?.21:.58,day?.79:night?.18:.55);for(const m of atlasMaterials)m.color.setRGB(day?1.12:night?.28:1,day?1.12:night?.24:1,day?1.10:night?.20:1);wallMat.color.setRGB(day?.74:night?.16:.51,day?.73:night?.15:.50,day?.70:night?.12:.48);railMat.color.setRGB(day?.16:night?.035:.12,day?.17:night?.038:.13,day?.17:night?.042:.13)},stats:()=>({landQuads:land.length,topQuads:top.length,wallQuads:seawall.length,infillQuads:infill.length,railSeamSegments:seamSegments,nonWalkable:true}),dispose(){scene.remove(group);group.traverse(o=>o.geometry?.dispose());for(const m of [landMat,topMat,walkwayMat,wallMat,railMat,...atlasMaterials])m.dispose();for(const t of [stone,wall,...atlas.map(q=>q.texture)]){t?.dispose();t?.userData?.bitmap?.close()}}};
}
