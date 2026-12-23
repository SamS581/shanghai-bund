import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { Water } from 'three/addons/objects/Water.js';
import { walk } from './navigation.js';
import './style.css';

const scene=new THREE.Scene();
scene.fog=new THREE.FogExp2(0xbac8ce,.00064);
const camera=new THREE.PerspectiveCamera(67,innerWidth/innerHeight,.08,3500);
camera.rotation.order='YXZ'; camera.position.set(0,1.68,0);camera.rotation.y=-Math.PI/2;
const renderer=new THREE.WebGLRenderer({antialias:true});
renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.setSize(innerWidth,innerHeight);
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.05;
renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
document.querySelector('#view').append(renderer.domElement);
const sun=new THREE.Vector3(-.65,.65,.42).normalize();
const sky=new Sky();sky.scale.setScalar(2900);scene.add(sky);
Object.assign(sky.material.uniforms.turbidity,{value:4.5});sky.material.uniforms.rayleigh.value=2;sky.material.uniforms.mieCoefficient.value=.006;sky.material.uniforms.mieDirectionalG.value=.8;sky.material.uniforms.sunPosition.value.copy(sun);
scene.add(new THREE.HemisphereLight(0xd7e8f5,0x8e7f6b,2.2));
const light=new THREE.DirectionalLight(0xffe0bb,3);light.position.copy(sun).multiplyScalar(130);light.castShadow=true;light.shadow.mapSize.set(2048,2048);Object.assign(light.shadow.camera,{left:-75,right:75,top:75,bottom:-75,near:1,far:260});light.shadow.bias=-.0003;scene.add(light,light.target);
const mat=(color,roughness=.84,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
const stone=mat(0xb9aa91),sand=mat(0xc8bba7),trim=mat(0xd7c6a9),dark=mat(0x33444e,.45,.2),roof=mat(0x657d73,.55,.15),glass=mat(0x7f9fae,.28,.6),metal=mat(0x46575d,.47,.65),asphalt=mat(0x696f70),ground=mat(0x8a897c);
const cube=new THREE.BoxGeometry(1,1,1);
function box(x,y,z,w,h,d,m,shadow=false){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=shadow;o.receiveShadow=true;scene.add(o);return o;}
let seed=817;function rand(){seed=(1664525*seed+1013904223)>>>0;return seed/4294967296;}
function pavement(){const c=document.createElement('canvas');c.width=c.height=512;const g=c.getContext('2d');for(let y=0;y<8;y++)for(let x=0;x<8;x++){let v=150+rand()*22;g.fillStyle=`rgb(${v},${v-4},${v-10})`;g.fillRect(x*64,y*64,63,63);}for(let i=0;i<25000;i++){const v=rand()>.5?255:10;g.fillStyle=`rgba(${v},${v},${v},.08)`;g.fillRect(rand()*512,rand()*512,2,2);}const t=new THREE.CanvasTexture(c);t.wrapS=t.wrapT=THREE.RepeatWrapping;t.repeat.set(3,58);t.colorSpace=THREE.SRGBColorSpace;return t;}
const paving=mat(0xffffff);paving.map=pavement();
box(-2,-.22,0,23,.44,430,paving);box(-21,-.26,0,17,.4,430,asphalt);box(-55,-.4,0,55,.7,490,ground);box(9,-1,0,1.2,2.1,430,stone);box(-13,.06,0,1.2,.13,430,trim);
function instances(items,material){const mesh=new THREE.InstancedMesh(cube,material,items.length);const o=new THREE.Object3D();items.forEach(([x,y,z,w,h,d],i)=>{o.position.set(x,y,z);o.scale.set(w,h,d);o.updateMatrix();mesh.setMatrixAt(i,o.matrix)});mesh.receiveShadow=true;scene.add(mesh);return mesh;}
const rails=[];for(let z=-210;z<210;z+=3){rails.push([8.6,.57,z,.17,1.15,.2]);rails.push([8.6,1.1,z+1.5,.14,.12,3]);rails.push([8.6,.45,z+1.5,.1,.08,3]);for(let j=1;j<6;j++)rails.push([8.6,.76,z+j*.5,.055,.64,.055]);}instances(rails,metal);
const lines=[];for(let z=-210;z<210;z+=10){lines.push([-21,-.045,z,.13,.018,5]);}instances(lines,mat(0xcecabc));
function historic(z,width,height,bays,kind){const x=-43;const floors=Math.max(3,Math.round(height/5));box(x,height/2,z,24,height,width,stone,true);
 const win=[],mold=[];for(let f=0;f<floors;f++){let y=3+f*(height-5)/floors;for(let b=0;b<bays;b++){const p=z-width/2+(b+.5)*width/bays;win.push([x+12.04,y,p,.16,2.5,width/bays*.43]);mold.push([x+12.13,y-1.42,p,.6,.28,width/bays*.59]);mold.push([x+12.1,y+1.42,p,.45,.23,width/bays*.59]);}box(x+12.3,y-2,z,.65,.22,width,trim)}
 instances(win,dark);instances(mold,trim);box(x,height,z,25,1.3,width+1,trim,true);box(x,height+.85,z,23,1,width-.9,sand);
 for(let b=0;b<=bays;b++){let p=z-width/2+b*width/bays;box(x+12.2,height*.45,p,.8,height*.72,.65,trim);}
 if(kind==='clock'){box(x+1,height+8,z,10,16,10,sand,true);box(x+1,height+16,z,11,1.3,11,trim);const clock=new THREE.Mesh(new THREE.CircleGeometry(2.1,48),mat(0xe5d6b3));clock.rotation.y=Math.PI/2;clock.position.set(x+6.03,height+10,z);scene.add(clock);box(x+6.1,height+10.7,z,.1,1.4,.12,dark);box(x+6.1,height+10,z+.55,.1,.12,1.2,dark);}
 if(kind==='dome'){const d=new THREE.Mesh(new THREE.SphereGeometry(7,40,20,0,Math.PI*2,0,Math.PI/2),roof);d.position.set(x,height+2,z);d.scale.y=.7;scene.add(d);box(x,height+1.3,z,15,2.6,15,trim);}
 if(kind==='pyramid'){const p=new THREE.Mesh(new THREE.ConeGeometry(12,16,4),roof);p.rotation.y=Math.PI/4;p.position.set(x,height+8,z);scene.add(p);}
}
historic(28,51,28,11,'dome');historic(-26,50,35,9,'clock');historic(-90,70,29,13);historic(-160,63,42,10,'pyramid');historic(85,57,29,10);historic(145,58,31,11);
function tower(x,z,w,h,d,kind){const group=new THREE.Group();scene.add(group);const seg=kind==='twist'?32:kind==='jin'?16:1;
 for(let j=0;j<seg;j++){let t=j/seg;const o=new THREE.Mesh(cube,glass);o.scale.set(w*(1-.36*t),h/seg+.15,d*(1-.30*t));o.position.set(x,h*(j+.5)/seg,z);o.rotation.y=kind==='twist'?t*1.7:0;group.add(o);}
 if(kind==='jin'){for(let k=0;k<8;k++){const t=k/8;box(x,h*.68+t*h*.28,z,w*(.52-t*.38),h*.048,d*(.52-t*.38),metal)}box(x,h-12,z,2.7,32,2.7,metal)}
 if(kind==='swfc'){box(x,h+1,z,w*.82,5,d*.7,metal);}
 if(seg===1){const strips=[];for(let i=1;i<h/8;i++)strips.push([x-w/2-.1,i*8,z,.25,.35,d]);instances(strips,metal);}
}
box(845,-.7,0,650,1,1900,ground);
for(let i=0;i<41;i++){let x=670+rand()*480,z=-820+i*40;let h=70+rand()*145;tower(x,z,25+rand()*34,h,25+rand()*35);}
tower(1030,235,70,632,70,'twist');tower(1110,142,57,492,48,'swfc');tower(985,96,54,420.5,54,'jin');
const pearlX=790,pearlZ=-255;
function cylinder(x,y,z,r1,r2,h,m){let o=new THREE.Mesh(new THREE.CylinderGeometry(r1,r2,h,24),m);o.position.set(x,y,z);scene.add(o);}
cylinder(pearlX,190,pearlZ,4.5,8,380,trim);for(const [h,r] of [[95,22],[263,26],[350,10]]){const o=new THREE.Mesh(new THREE.SphereGeometry(r,32,24),mat(0xa46570,.31,.35));o.position.set(pearlX,h,pearlZ);scene.add(o);}cylinder(pearlX,411,pearlZ,1,2,114,metal);
const n=128,arr=new Uint8Array(n*n*4);for(let j=0;j<n;j++)for(let i=0;i<n;i++){let a=(j*n+i)*4;arr[a]=128+20*Math.sin(i*.31+j*.12);arr[a+1]=128+18*Math.cos(j*.43-i*.18);arr[a+2]=245;arr[a+3]=255;}const normals=new THREE.DataTexture(arr,n,n);normals.wrapS=normals.wrapT=THREE.RepeatWrapping;normals.needsUpdate=true;
const river=new Water(new THREE.PlaneGeometry(610,2400),{textureWidth:512,textureHeight:512,waterNormals:normals,sunDirection:sun,sunColor:0xffeee0,waterColor:0x416b76,distortionScale:2.1,fog:true});river.rotation.x=-Math.PI/2;river.position.set(313,-.95,0);scene.add(river);
const keys=new Set();const canvas=renderer.domElement;
addEventListener('keydown',e=>{if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','ShiftLeft'].includes(e.code)){e.preventDefault();keys.add(e.code)}});
addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
document.querySelector('#start').onclick=()=>canvas.requestPointerLock();
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';keys.clear()});
document.addEventListener('mousemove',e=>{if(document.pointerLockElement===canvas){camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-1.15,1.15)}});
for(const [id,yaw] of [['east',-Math.PI/2],['west',Math.PI/2]])document.querySelector('#'+id).onclick=()=>{camera.rotation.y=yaw;camera.rotation.x=0;};
let prev=performance.now(),frames=0,elapsed=0;const status=document.querySelector('#status');
function frame(now){let dt=Math.min((now-prev)/1000,.05);prev=now;const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown')),s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));const p=walk(camera.position,camera.rotation.y,f,s,dt,keys.has('ShiftLeft'));camera.position.x=p.x;camera.position.z=p.z;river.material.uniforms.time.value+=dt;renderer.render(scene,camera);frames++;elapsed+=dt;if(elapsed>.6){status.textContent=`Walkable 360 m · ${Math.round(frames/elapsed)} FPS (local) · illustrative`;frames=0;elapsed=0;}requestAnimationFrame(frame);}
addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight)});
window.__bund={camera,renderer};requestAnimationFrame(frame);
