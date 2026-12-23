import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {assetUrl} from './assets.js';
import {map,shoreline} from './geography.js';
import track from '../data/reconstruction/aerial-track.json' with {type:'json'};
import data from '../data/reconstruction/aerial-dense.json' with {type:'json'};
const capture=new URLSearchParams(location.search).has('capture');
const scene=new THREE.Scene();scene.background=new THREE.Color(0x6c91a1);
const camera=new THREE.PerspectiveCamera(data.verticalFov,innerWidth/innerHeight,1,1600);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setSize(innerWidth,innerHeight);document.querySelector('#view').append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=false;controls.enabled=false;controls.minDistance=5;controls.maxDistance=700;
async function unpack(encoded){const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();}
const [meshBytes,pointBytes,colorBytes,tex]=await Promise.all([unpack(data.positionsGzip),unpack(track.positionsGzipDM),unpack(track.colorsGzipRGB),new THREE.TextureLoader().loadAsync(assetUrl('video/'+data.texture))]);
tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;
const q=new Int16Array(meshBytes),positions=[],uv=[],valid=[],indices=[];
for(let y=0;y<data.height;y++)for(let x=0;x<data.width;x++){
 const i=y*data.width+x,ok=q[i*3]!==-32768;valid.push(ok);
 for(let k=0;k<3;k++)positions.push(ok?data.datum[k]+q[i*3+k]*data.scaleQuantization:0);
 uv.push((x*data.stride+.5)/data.sourceSize[0],1-(y*data.stride+.5)/data.sourceSize[1]);
}
const edge=(a,b)=>Math.hypot(positions[a*3]-positions[b*3],positions[a*3+1]-positions[b*3+1],positions[a*3+2]-positions[b*3+2]);
function tri(a,b,c){if(valid[a]&&valid[b]&&valid[c]&&Math.max(edge(a,b),edge(b,c),edge(c,a))<8)indices.push(a,b,c);}
for(let y=0;y<data.height-1;y++)for(let x=0;x<data.width-1;x++){let a=y*data.width+x,b=a+1,c=a+data.width,d=c+1;tri(a,c,b);tri(b,c,d);}
const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geo.setIndex(indices);geo.computeBoundingSphere();
const mesh=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({map:tex,side:THREE.DoubleSide,toneMapped:false,alphaTest:.4}));scene.add(mesh);
const qp=new Int16Array(pointBytes),rgb=new Uint8Array(colorBytes),p=new Float32Array(qp.length),c=new Float32Array(rgb.length);for(let i=0;i<qp.length;i++){p[i]=track.datum[i%3]+qp[i]*.1;c[i]=rgb[i]/255;}
const pg=new THREE.BufferGeometry();pg.setAttribute('position',new THREE.BufferAttribute(p,3));pg.setAttribute('color',new THREE.BufferAttribute(c,3));pg.computeBoundingSphere();
const cloud=new THREE.Points(pg,new THREE.PointsMaterial({vertexColors:true,size:.7,sizeAttenuation:true}));cloud.visible=false;scene.add(cloud);
const lines=new THREE.Group();const lineMat=new THREE.LineBasicMaterial({color:0xb3dbe3,transparent:true,opacity:.8});
for(const b of map.west){if(b.ring.every(v=>v[1]<-380||v[1]>350))continue;const ring=b.ring.map(v=>new THREE.Vector3(v[0],.1,v[1]));ring.push(ring[0]);lines.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(ring),lineMat));}
const shore=[];for(let z=-380;z<350;z+=3)shore.push(new THREE.Vector3(shoreline(z)[0],.1,z));lines.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(shore),new THREE.LineBasicMaterial({color:0x52ffc4})));lines.visible=false;scene.add(lines);
let selected=10,orbit=false;
function select(i){selected=THREE.MathUtils.clamp(i,0,track.views.length-1);const v=track.views[selected];orbit=false;controls.enabled=false;camera.position.fromArray(v.camera);camera.up.fromArray(v.up);controls.target.copy(camera.position).add(new THREE.Vector3(...v.forward).multiplyScalar(170));camera.lookAt(controls.target);camera.fov=data.verticalFov;camera.updateProjectionMatrix();}
function overview(){orbit=true;controls.enabled=true;camera.up.set(0,1,0);camera.position.set(290,380,-390);controls.target.set(-45,12,-40);camera.fov=55;camera.updateProjectionMatrix();controls.update();}
select(10);
const button=(sel,label,fn)=>{const b=document.querySelector(sel);if(b){b.textContent=label;b.onclick=fn;}};
document.querySelector('#local-blend-study').hidden=true;document.querySelector('#wet-paving').hidden=true;document.querySelector('header h1').textContent='Aerial Bund capture · calibrated 3D surface';document.querySelector('header p').textContent='Actual drone imagery · approximate geographic alignment · incomplete geometry';
document.querySelector('#guide p').textContent='Choose captured camera positions, or orbit through the 3D surface. The distant backside was not captured.';
button('#start','Orbit the measured surface',overview);button('#east','Reference camera',()=>select(10));button('#west','First camera',()=>select(0));button('#north','Next camera',()=>select(selected+1));button('#south','Previous camera',()=>select(selected-1));button('#photo','Show sparse points / dense surface',()=>{mesh.visible=!mesh.visible;cloud.visible=!mesh.visible});button('#daylight','Toggle geographic outlines',()=>{lines.visible=!lines.visible});button('#weather','Return to mapped waterfront',()=>{location.search=''});
for(const id of ['#captured-facade','#dense-capture','#plaza','#panorama-study','#skyline-capture','#skyline-stereo','#skyline-july','#customs-close','#video-walk','#video-context','#lion-study','#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck','#neural-row','#neural-relief']){const b=document.querySelector(id);if(b)b.hidden=true;}
const credit=document.querySelector('#attribution');credit.textContent='changen chan · Pexels · modified aerial video';credit.href='https://www.pexels.com/video/aerial-view-of-shanghai-bund-skyline-33765200/';document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
function frame(){if(orbit)controls.update();renderer.render(scene,camera);document.querySelector('#status').textContent='Aerial 3D capture · '+(mesh.visible?Math.round(indices.length/3).toLocaleString()+' textured triangles':track.display_points+' sparse points')+' · '+(orbit?'expanded view':track.views[selected].name);if(!capture)requestAnimationFrame(frame);}
window.__bundAerial={camera,renderer,select,overview,step:frame,showMap:b=>{lines.visible=b},sparse:b=>{cloud.visible=b;mesh.visible=!b},stats:{triangles:indices.length/3,views:track.registered,points:track.points,directSupport:data.directSupport,track:track.estimatedTrackLengthM,ground:track.groundInliers,holdout:track.shorelineHoldoutErrorsM,medianDepth:data.stats.median_depth_disagreement_m}};
frame();
