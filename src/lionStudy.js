import * as THREE from 'three';
import {assetUrl} from './assets.js';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {capturedLion,lionInfo,southLionInfo} from './videoLion.js';
const params=new URLSearchParams(location.search),capture=params.has('capture'),south=params.get('southLion')==='1',info=south?southLionInfo:lionInfo;
const scene=new THREE.Scene();scene.background=new THREE.Color(0x9a9e9d);
const camera=new THREE.PerspectiveCamera(42,innerWidth/innerHeight,.05,50);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.75));renderer.setSize(innerWidth,innerHeight);document.querySelector('#view').append(renderer.domElement);
const model=await capturedLion({south});scene.add(model);
const stone=await new THREE.TextureLoader().loadAsync(assetUrl('materials/hsbc-lion-plinth.webp'));stone.colorSpace=THREE.SRGBColorSpace;
const pedestal=new THREE.Mesh(new THREE.BoxGeometry(2.55,.48,1.38),new THREE.MeshStandardMaterial({map:stone,color:0xc2bbb0,roughness:.92}));pedestal.position.y=-.24;scene.add(pedestal);
scene.add(new THREE.HemisphereLight(0xffffff,0x77736a,1.8));const sun=new THREE.DirectionalLight(0xffebd4,2);sun.position.set(3,5,4);scene.add(sun);
const controls=new OrbitControls(camera,renderer.domElement);controls.target.set(0,.58,0);controls.minDistance=2;controls.maxDistance=7;controls.enableDamping=true;
function setView(i){const pos=[[.1,1.48,3.9],[-2.8,1.50,2.9],[2.8,1.7,2.6],[.3,1.6,-3.7]][i];camera.position.set(...pos);controls.update();}
setView(0);
const button=(id,label,fn)=>{const b=document.querySelector(id);b.textContent=label;b.onclick=fn};
document.querySelector('#local-blend-study').hidden=true;document.querySelector('#wet-paving').hidden=true;document.querySelector('header h1').textContent=south?'HSBC south lion · captured silhouette':'HSBC north lion · captured silhouette';document.querySelector('header p').textContent='March 2026 photographs from video · reconstructed volume, approximate size';
document.querySelector('#guide p').textContent='Drag to orbit · scroll to zoom · backside and concavities inferred';
button('#start','Front view',()=>setView(0));button('#east',south?'Tail side':'Roaring head',()=>setView(1));button('#west',south?'Quiet head':'Tail side',()=>setView(2));button('#north','Unobserved rear',()=>setView(3));button('#south',south?'Inspect roaring north lion':'Inspect quiet south lion',()=>{const next=new URLSearchParams(location.search);if(south)next.delete('southLion');else next.set('southLion','1');location.search=next.toString();});
button('#photo','Show in mapped Bund',()=>{location.search='?lionClose=1'+(south?'&southLion=1':'')});button('#weather','Return to mapped waterfront',()=>{location.search=''});
for(const id of ['#daylight','#captured-facade','#dense-capture','#plaza','#panorama-study','#skyline-capture','#skyline-stereo','#skyline-july','#customs-close','#video-walk','#video-context','#lion-study','#track-study','#extended-dense','#aerial-study','#flower-walk','#corrected-track','#corrected-overlay','#southern-row','#realism-preview','#north-deck','#neural-row','#neural-relief'])document.querySelector(id).hidden=true;
document.querySelector('#attribution').textContent='LOVE SHANGHAI · March 2026 video · CC BY 4.0';document.querySelector('#attribution').href='https://www.youtube.com/watch?v=zBaL5GRhd0U';document.querySelector('#height-credit').hidden=true;document.querySelector('#facade-credit').hidden=true;
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);});
function frame(){controls.update();renderer.render(scene,camera);document.querySelector('#status').textContent='Reconstructed silhouette volume · '+info.hull_triangles.toLocaleString()+' triangles · inferred rear';if(!capture)requestAnimationFrame(frame);}
window.__bundLion={camera,renderer,select:setView,step:frame,stats:info};frame();
