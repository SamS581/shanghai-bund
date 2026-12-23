import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {map,shoreline} from './geography.js';
import originalData from '../data/reconstruction/extended-video-track.json' with {type:'json'};
import correctedData from '../data/reconstruction/corrected-street-track.json' with {type:'json'};
const corrected=new URLSearchParams(location.search).get('correctedTrack')==='1';
const data=corrected?correctedData:originalData;
const capture=new URLSearchParams(location.search).has('capture');
const scene=new THREE.Scene();scene.background=new THREE.Color(0x171e27);
const captureGroup=new THREE.Group();scene.add(captureGroup);
const camera=new THREE.PerspectiveCamera(60,innerWidth/innerHeight,.1,900);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.5));renderer.setSize(innerWidth,innerHeight);document.querySelector('#view').append(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=true;controls.minDistance=1;controls.maxDistance=350;
async function unpack(encoded){const bytes=Uint8Array.from(atob(encoded),c=>c.charCodeAt(0));return new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();}
const [posBytes,colorBytes]=await Promise.all([unpack(data.positionsGzipCM),unpack(data.colorsGzipRGB)]);
const q=new Int16Array(posBytes),rgb=new Uint8Array(colorBytes),pos=new Float32Array(q.length),color=new Float32Array(rgb.length);
for(let i=0;i<q.length;i++){pos[i]=data.datum[i%3]+q[i]*.01;color[i]=rgb[i]/255;}
const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(pos,3));g.setAttribute('color',new THREE.BufferAttribute(color,3));g.computeBoundingSphere();
const pts=new THREE.Points(g,new THREE.ShaderMaterial({vertexColors:true,uniforms:{pixels:{value:innerHeight*renderer.getPixelRatio()}},vertexShader:'varying vec3 c; uniform float pixels; void main(){c=color;vec4 p=modelViewMatrix*vec4(position,1.0);gl_Position=projectionMatrix*p;gl_PointSize=clamp(.095*projectionMatrix[1][1]*pixels*.5/max(0.1,-p.z),1.7,8.0);}',fragmentShader:'varying vec3 c; void main(){if(length(gl_PointCoord-.5)>.5)discard;gl_FragColor=vec4(c,1.0);}'}));captureGroup.add(pts);
const pathPts=data.views.map(v=>new THREE.Vector3(...v.camera));const route=new THREE.Line(new THREE.BufferGeometry().setFromPoints(pathPts),new THREE.LineBasicMaterial({color:0x52e9b1}));captureGroup.add(route);
const markers=new THREE.Points(new THREE.BufferGeometry().setFromPoints(pathPts),new THREE.PointsMaterial({color:0x7bffd1,size:.32,sizeAttenuation:true}));captureGroup.add(markers);
const outlines=new THREE.Group();scene.add(outlines);const lineMat=new THREE.LineBasicMaterial({color:0x677c91,transparent:true,opacity:.55});
for(const b of map.west){const ring=b.ring;if(ring.every(p=>p[1]<50||p[1]>440))continue;const nodes=ring.map(p=>new THREE.Vector3(p[0],-.2,p[1]));nodes.push(nodes[0]);outlines.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(nodes),lineMat));}
const shore=[];for(let z=40;z<=440;z+=2)shore.push(new THREE.Vector3(shoreline(z)[0],-.2,z));
outlines.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(shore),new THREE.LineBasicMaterial({color:0x519ec6})));
const center=pathPts.reduce((o,v)=>o.add(v),new THREE.Vector3()).multiplyScalar(1/pathPts.length);
let selected=0,overview=true,uncorrected=false;
function originalAlignment(b){if(!corrected)return;uncorrected=b;const reg=data.registration,anchor=new THREE.Vector3(...reg.anchor);if(b){const theta=-THREE.MathUtils.degToRad(reg.yawCorrectionDegrees),scale=1/reg.scaleCorrection;captureGroup.rotation.y=theta;captureGroup.scale.setScalar(scale);captureGroup.position.copy(anchor.clone().sub(anchor.clone().applyAxisAngle(new THREE.Vector3(0,1,0),theta).multiplyScalar(scale)));}else{captureGroup.position.set(0,0,0);captureGroup.rotation.set(0,0,0);captureGroup.scale.setScalar(1);}}
function showOverview(){overview=true;camera.up.set(0,1,0);controls.target.copy(center);camera.position.copy(center).add(corrected?new THREE.Vector3(135,235,-150):new THREE.Vector3(65,95,-50));camera.fov=55;camera.updateProjectionMatrix();controls.update();}
function select(i){selected=THREE.MathUtils.clamp(i,0,data.views.length-1);overview=false;const v=data.views[selected];camera.position.fromArray(v.camera);camera.up.fromArray(v.up);controls.target.copy(camera.position).add(new THREE.Vector3(...v.forward).multiplyScalar(12));camera.fov=60;camera.updateProjectionMatrix();controls.update();}
showOverview();
const btn=(id,label,fn)=>{const b=document.querySelector(id);if(b){b.textContent=label;b.onclick=fn;}};
document.querySelector('#local-blend-study').hidden=true;document.querySelector('#wet-paving').hidden=true;document.querySelector('header h1').textContent=corrected?'Geographically corrected street capture':'Connected video capture · historic Bund';
document.querySelector('header p').textContent='March 2026 · measured-from-images sparse geometry · approximate geographic alignment';
document.querySelector('#guide p').textContent='Drag to orbit · scroll to zoom · switch between the actual reconstructed camera positions.';
btn('#start','Overview of recovered route',showOverview);btn('#east','First capture',()=>select(0));btn('#west','Last capture',()=>select(data.views.length-1));btn('#north','Next capture',()=>select(selected+1));btn('#south','Previous capture',()=>select(selected-1));
btn('#photo','Show/hide map outlines',()=>{outlines.visible=!outlines.visible;});
if(corrected)btn('#daylight','Toggle original / corrected placement',()=>originalAlignment(!uncorrected));btn('#weather','Return to mapped waterfront',()=>{location.search='';});
for(const id of [...(corrected?[]:['#daylight']),'#captured-facade','#dense-capture','#plaza','#panorama-study','#skyline-capture','#skyline-stereo','#skyline-july','#customs-close','#video-walk','#video-context','#lion-study','#neural-row','#neural-relief','#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck']){const b=document.querySelector(id);if(b)b.hidden=true;}
const credit=document.querySelector('#attribution');credit.textContent='LOVE SHANGHAI · March 2026 video · CC BY 4.0';credit.href='https://www.youtube.com/watch?v=zBaL5GRhd0U';
document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);pts.material.uniforms.pixels.value=innerHeight*renderer.getPixelRatio();});
function frame(){controls.update();renderer.render(scene,camera);document.querySelector('#status').textContent=(corrected?'Corrected sparse street reconstruction'+(uncorrected?' (original alignment)':' (map control fit)'):'Connected sparse video reconstruction')+' · '+data.registered+' registered views · '+Math.round(data.extended_path_length_m)+' m path (estimated) · '+(overview?'overview':data.views[selected].name);if(!capture)requestAnimationFrame(frame);}
window.__bundTrack={camera,renderer,select,overview:showOverview,step:frame,originalAlignment,stats:{registration:data.registration,registered:data.registered,points:data.points,displayPoints:data.display_points,shared:data.shared,holdout:data.holdout_median_m,length:data.extended_path_length_m,views:data.views}};
frame();
