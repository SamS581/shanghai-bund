/* Export prior photo-informed actual architectural models in common survey coordinates.
 * Existing texture asset paths are retained, no image content included. */
import * as THREE from 'three';
import {addLandmark,landmarkBodyHeights,frontEdge} from '../../src/landmarks.js';
import {centralRowKeys} from '../../src/centralRow.js';
import {readFile,writeFile} from 'node:fs/promises';
import {gzipSync,gunzipSync} from 'node:zlib';
import {resolve} from 'node:path';
const out=resolve(process.argv[2]??'../quality-pilot-387/landmarks.json.gz');
const data=JSON.parse(await readFile('data/bund-osm.json','utf8'));
const tex=name=>{const t=new THREE.Texture();t.name=name;t.userData.assetPath='public/'+name;t.colorSpace=THREE.SRGBColorSpace;return t};
const face=name=>tex('facades/'+name+'.webp');
const stone=new THREE.MeshStandardMaterial({map:tex('materials/sandstone_blocks_04_color.webp'),color:0xe0dacf,roughness:.85});
const central=Object.fromEntries(centralRowKeys.map(k=>[k,face(k+'-facade')]));
const dayKeys=['customs-clock-east-2022','customs-clock-south-2022','customs-shaft-east-2022','customs-shaft-south-2022','hsbc-dome-stone-2022','hsbc-drum-2022'];
const southKeys=['no6-gothic-front','no5-nissin-front','no3-union-east','no3-union-north','no3-union-corner'];
const reliefData=JSON.parse(await readFile('data/reconstruction/no6-relief.json','utf8')),relief=new Int8Array(gunzipSync(Buffer.from(reliefData.valuesGzipCM,'base64')));
const map={customs:face('customs-facade'),hsbc:face('hsbc-facade'),hsbcCrown:face('hsbc-crown'),peace:face('peace-facade'),merchants:face('merchants-facade'),telegraph:face('telegraph-facade'),bank:face('bank-of-china-facade'),taiwanSouth:face('taiwan-south'),customsPortico:{gates:['customs-gate-right','customs-gate-center','customs-gate-left'].map(face),column:face('customs-column-stone'),paving:face('customs-sidewalk')},central,dayLandmark2022:Object.fromEntries(dayKeys.map(k=>[k,face(k)])),southern:{textures:Object.fromEntries(southKeys.map(k=>[k,face(k)])),relief,reliefData},northern:Object.fromEntries(['no27-east','no27-corner','no26-east'].map(k=>[k,face(k)]))};
const manifest={version:1,source:'Existing mapped photo-informed landmark geometry; dimensions approximations, source maps existing provenance; no raw photo contents',landmarks:[]};
for(const q of data.west){
 if(!(q.id in landmarkBodyHeights))continue;
 const scene=new THREE.Scene();const g=addLandmark(scene,q,stone,false,map);if(!g)continue;scene.updateMatrixWorld(true);
 const bunch=new Map();let nmesh=0;
 scene.traverse(o=>{if(!o.isMesh||Array.isArray(o.material))return;const m=o.material,info={color:m.color?.toArray()??[1,1,1],roughness:m.roughness??.8,metalness:m.metalness??0,texture:m.map?.userData?.assetPath??null,repeat:m.map?.repeat?.toArray()??[1,1],alphaTest:m.alphaTest??0,fixedPhoto:!!m.userData?.fixedPhoto};
  const key=JSON.stringify(info);let b=bunch.get(key);if(!b){b={material:info,position:[],uv:[],normal:[],indices:[]};bunch.set(key,b)}
  const a=o.geometry.attributes.position,u=o.geometry.attributes.uv,n=o.geometry.attributes.normal,ind=o.geometry.index,normalMatrix=new THREE.Matrix3().getNormalMatrix(o.matrixWorld),p=new THREE.Vector3(),norm=new THREE.Vector3(),offset=b.position.length/3;
  for(let i=0;i<a.count;i++){p.fromBufferAttribute(a,i).applyMatrix4(o.matrixWorld);b.position.push(...p);if(n)norm.fromBufferAttribute(n,i).applyMatrix3(normalMatrix).normalize();else norm.set(0,1,0);b.normal.push(...norm);b.uv.push(u?u.getX(i):0,u?u.getY(i):0);}
  for(let i=0;i<(ind?.count??a.count);i++)b.indices.push(offset+(ind?ind.getX(i):i));nmesh++;
 });
 const parts=[...bunch.values()];const bounds=new THREE.Box3().setFromObject(scene);manifest.landmarks.push({id:q.id,name:q.name,bodyHeight:landmarkBodyHeights[q.id],frontEdge:frontEdge(q.ring),bounds:[bounds.min.toArray(),bounds.max.toArray()],nmesh,parts});
}
await writeFile(out,gzipSync(JSON.stringify(manifest),{level:6}));
console.log(JSON.stringify(manifest.landmarks.map(q=>({id:q.id,name:q.name,meshes:q.nmesh,materials:q.parts.length,vertices:q.parts.reduce((a,b)=>a+b.position.length/3,0),triangles:q.parts.reduce((a,b)=>a+b.indices.length/3,0),bounds:q.bounds})),null,2));
