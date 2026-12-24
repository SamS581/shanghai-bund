import {createPearlLandmark} from './pearlLandmark.js';
import {createFoliageBacking} from './foliageBacking.js';
import {createRouteContext,contextEdge} from './routeContext.js';
import * as THREE from 'three';
import {SparkRenderer,SplatMesh} from '@sparkjsdev/spark';
import {SplatTileStream} from './splatTileStream.js';
import {FarPhotoDetail} from './farPhotoDetail.js';
import {WestPhotoSurfaces} from './westPhotoSurfaces.js';
import {HistoricConsensus} from './historicConsensus.js';
import {OwnerWestDay} from './ownerWestDay.js';
import {createWestBorder} from './westBorder.js';
import {HistoricTimeFacades} from './historicTimeFacades.js';
import {GroundTileStream} from './groundTileStream.js';
import {applyGroundLampLight} from './groundLampLight.js';
import {createRouteCrowd} from './routeCrowd.js';
import {createSky,readTexture,PhotoWaterLayer} from './routeEnvironment.js';
import {createRouteFixtures,centerX,groundY,edgeX,routeZ,setRailDetail,clipRailGroundX,railCollisionX} from './routeFixtures.js';

import groundRoute from '../data/reconstruction/mapillary-route-490.json';
import pilot from '../data/reconstruction/mapillary-highres-pilot-manifest.json';
const el=id=>document.getElementById(id), status=el('status');
const renderer=new THREE.WebGLRenderer({antialias:false,preserveDrawingBuffer:true,stencil:true});
renderer.setPixelRatio(1);renderer.outputColorSpace=THREE.LinearSRGBColorSpace;renderer.toneMapping=THREE.NoToneMapping;
renderer.setClearColor(new THREE.Color(.42,.44,.47),1);document.body.prepend(renderer.domElement);
const scene=new THREE.Scene(),detailScene=new THREE.Scene();
let detailLayer=null,detailEnabled=false,lightingMode='dusk',sceneRead=null,sceneLoadComplete=false;
let longitudinalLayers=[];const updateLongitudinal=cam=>Promise.all([...longitudinalLayers.map(l=>l.update(cam)),pearlLandmark?.update(cam),upperLandmark?.update(cam),eastFacadeLandmark?.update(cam),nightFacadeLandmark?.update(cam)]);
let westLayer=null,westBorder=null,eastLayer=null,historicLayer=null,ownerWestDay=null,historicConsensus=null,overcastDay=false;
const camera=new THREE.PerspectiveCamera(pilot.fovDegrees,1,.05,6500);
const spark=new SparkRenderer({renderer,sortRadial:false,preBlurAmount:.3,blurAmount:0,minAlpha:1/255,maxStdDev:Math.sqrt(11.1),accumExtSplats:true,enableLod:false});
// Source photos, projected textures and the training renderer all use display
// RGB. Preserve this convention in the standalone viewer instead of letting
// Spark apply sRGB->linear when the renderer target is LinearSRGBColorSpace.
// Keep the original conversion available for independent framebuffer QA.
let displayRGB=false;
const sparkBeforeRender=spark.onBeforeRender.bind(spark);
spark.onBeforeRender=(...args)=>{sparkBeforeRender(...args);if(displayRGB)spark.uniforms.encodeLinear.value=false;};

scene.add(spark);
let routeContext=null,foliageBacking=null,pearlLandmark=null,upperLandmark=null,eastFacadeLandmark=null,nightFacadeLandmark=null;
function syncUpper(mode){const meta=sceneMeta?.upperLandmarks;const enabled=!!meta&&meta.default===true&&(meta.modes?meta.modes.includes(mode):mode===meta.mode);upperLandmark?.setMode(mode,overcastDay);detailLayer?.setUpperClip(meta,enabled);eastLayer?.setUpperClip(meta,enabled);for(const layer of longitudinalLayers)layer.setUpperClip(meta,enabled);}
function syncPearl(mode){const meta=sceneMeta?.pearlLandmark;const enabled=!!meta&&meta.default===true&&(meta.modes?meta.modes.includes(mode):mode===meta.mode);pearlLandmark?.setMode(mode,overcastDay);detailLayer?.setPearlClip(meta,enabled);eastLayer?.setPearlClip(meta,enabled);for(const layer of longitudinalLayers)layer.setPearlClip(meta,enabled);}
let skyLayer=null,waterLayer=null,fixturesLayer=null,fallbackFloor=null,sceneMeta=null,crowdLayer=null;
let model=null,stream=null, selected=pilot.views.find(v=>v.role==='holdout'&&v.heading===270&&v.pitch===0)??pilot.views[0];
const pilotOrigin=new THREE.Vector3(...pilot.worldOriginM);
let origin=pilotOrigin.clone();
const pilotPath=pilot.views.filter(v=>v.role==='train'&&v.heading===0&&v.pitch===0).map(v=>new THREE.Vector3(...v.cameraWorldM).sub(origin)).sort((a,b)=>a.z-b.z);
let path=pilotPath;
const station=el('routeStation'),progress=el('routeProgress');
let routeDistances=[];
function refreshStations(){
 station.replaceChildren();routeDistances=[0];
 for(let i=1;i<path.length;i++)routeDistances.push(routeDistances[i-1]+Math.hypot(path[i].x-path[i-1].x,path[i].z-path[i-1].z));
 if(!path.length)return;
 const total=routeDistances.at(-1), targets=[0];for(let v=50;v<total-10;v+=50)targets.push(v);if(total>0)targets.push(total);
 for(const t of targets){let i=0;while(i<routeDistances.length-1&&routeDistances[i]<t)i++;const o=document.createElement('option');o.value=String(i);o.textContent=Math.round(routeDistances[i])+' m / '+Math.round(total)+' m';station.append(o)}
 station.disabled=path.length<2;
}
function setStation(i){
 if(!Number.isInteger(i)||i<0||i>=path.length)return;
 camera.position.copy(path[i]);camera.position.y=eyeY(camera.position.x,camera.position.z);
 camera.quaternion.setFromAxisAngle(new THREE.Vector3(0,1,0),-Math.PI/2);
 camera.updateMatrixWorld(true);skyLayer?.update(camera);
 return Promise.all([stream?.update(camera.position.z+origin.z),groundStream?.update(camera.position.z+origin.z),waterLayer?.update(camera,0),detailLayer?.update(camera),westLayer?.update(camera),eastLayer?.update(camera),ownerWestDay?.update(camera),updateLongitudinal(camera)]);
}
function updateProgress(){
 if(!path.length||!routeDistances.length)return;
 let best=0,dist=Infinity;for(let i=0;i<path.length;i++){const d=(path[i].x-camera.position.x)**2+(path[i].z-camera.position.z)**2;if(d<dist){best=i;dist=d}}
 let text=Math.round(routeDistances[best])+' / '+Math.round(routeDistances.at(-1))+' m';
 if(sceneMeta?.splat){const z=camera.position.z+origin.z;const t=sceneMeta.splat.tiles.find(t=>t.kind==='near'&&z>=t.coreZ[0]&&z<=t.coreZ[1]);if(t?.qualityCountsFull){const q=t.qualityCountsFull;text+=' · '+(q.adaptivePilot>q.convertedLegacy+q.measuredUntrained?'Adaptive pilot':q.convertedLegacy>q.measuredUntrained?'Converted learned field':'Measured seeds');}}
 progress.textContent=text;
}
station.onchange=()=>setStation(Number(station.value)).catch(e=>{status.textContent=e.message});
refreshStations();
const views=el('views');
for(const v of pilot.views.filter(v=>v.role==='holdout'||(v.heading===0&&v.pitch===0))){const op=document.createElement('option');op.value=v.name;op.textContent=`${v.role==='holdout'?'Withheld':'Training'} · ${v.photoId.slice(-5)} · ${v.heading}° / ${v.pitch}°`;views.append(op)}
let square=false,diagnosticSize=512;
function resize(){const w=square?diagnosticSize:innerWidth,h=square?diagnosticSize:innerHeight;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix()}
window.addEventListener('resize',resize);resize();
function pose(v,offset=[0,0,0]) {
 selected=v;views.value=v.name;
 const [w,x,y,z]=v.quatWXYZ,rot=new THREE.Quaternion(x,y,z,w).invert();
 // COLMAP camera: +X right, +Y down, +Z forward. Three.js +Y up, -Z forward.
 camera.quaternion.copy(rot.multiply(new THREE.Quaternion(1,0,0,0)));
 camera.position.set(...v.cameraWorldM).sub(origin).add(new THREE.Vector3(...offset));camera.updateMatrixWorld(true);
}
pose(selected);
async function load(bytes,name){
 status.textContent='Loading Gaussian field…';clearEnvironment();
 if(stream){stream.dispose();stream=null;origin=pilotOrigin.clone();groundStream?.setOrigin(origin);path=pilotPath;refreshStations();pose(selected)}
 if(model){scene.remove(model);model.dispose();model=null}
 const m=new SplatMesh({fileBytes:bytes,fileName:name,extSplats:true,enableLod:false});
 scene.add(m);await m.initialized;model=m;model.maxSh=2;
 status.textContent='Loaded '+name+' · '+(model.extSplats?.numSplats??model.packedSplats?.numSplats??'')+' splats';
 return model;
}
el('file').onchange=async e=>{try{let f=e.target.files[0];if(f)await load(new Uint8Array(await f.arrayBuffer()),f.name)}catch(e){status.textContent='Load failed: '+e.message;console.error(e)}};
async function loadFolder(files){
 const index=new Map(Array.from(files).map(f=>[f.name,f]));
 const mf=index.get('scene-manifest.json')??index.get('tile-manifest.json');if(!mf)throw Error('Folder must contain scene-manifest.json or tile-manifest.json');
 const doc=JSON.parse(await mf.text()),meta=doc.splat??doc;for(const t of meta.tiles)if(!index.has(t.file))throw Error('Missing '+t.file);
 clearEnvironment();if(doc.splat){clearAtlas();sceneMeta=doc;setRailDetail(doc.railDetail??null);overcastDay=!!doc.environment?.overcastDaySky?.default;el('overcastDay').disabled=!doc.environment?.overcastDaySky;el('overcastDay').checked=overcastDay;displayRGB=!!doc.displayRGB;el('lightingMode').disabled=true;}

 if(model){scene.remove(model);model.dispose();model=null}if(stream)stream.dispose();
 origin=new THREE.Vector3(...meta.sceneOriginM);groundStream?.setOrigin(origin);path=meta.routePointsM.map(v=>new THREE.Vector3(...v).sub(origin)).sort((a,b)=>a.z-b.z);refreshStations();
 stream=new SplatTileStream({scene,manifest:meta,read:async n=>new Uint8Array(await index.get(n).arrayBuffer()),maxNear:3,onChange:st=>status.textContent=st.near+' near tile(s) · '+st.points.toLocaleString()+' splats'});
 pose(selected);if(camera.position.z<path[0].z||camera.position.z>path.at(-1).z){camera.position.copy(path[Math.floor(path.length/2)]);camera.position.y=eyeY(camera.position.x,camera.position.z)}
 await stream.update(camera.position.z+origin.z);
 if(doc.splat){
  const read=async n=>{const f=index.get(n);if(!f)throw Error('Missing scene asset '+n);return f};sceneRead=read;
  if(doc.pavement){const cp=doc.coherentPavement,stoneTexture=cp?await readTexture(read,cp.stoneFile,{repeat:true}):null,grainTexture=cp?.grainFile?await readTexture(read,cp.grainFile,{repeat:true}):null;groundStream=new GroundTileStream({scene,meta:doc.pavement,read,origin,maxNear:4,coherentMeta:cp,stoneTexture,grainTexture,clipEdge:doc.railDetail?.version>=2?clipRailGroundX:null,nativePaving:doc.nativePavingDetail??null});el('coherentGround').disabled=!cp;el('coherentGround').checked=!!cp?.default;await groundStream.update(camera.position.z+origin.z)}
  if(doc.environment?.skyFile){
   const skyTex=await readTexture(read,doc.environment.skyFile);skyLayer=createSky(scene,skyTex);
   if(doc.environment?.waterTileFile){const waterTile=await readTexture(read,doc.environment.waterTileFile,{repeat:true});waterLayer=new PhotoWaterLayer({scene,origin,edge:doc.routeContext?contextEdge:edgeX,zmin:routeZ[0],zmax:routeZ[1],contextEdge:!!doc.routeContext,sources:doc.environment.waterSources??[],read,waterTile,skyTex,oppositeBankProfile:doc.environment.oppositeBankProfile,nearWaterFit:doc.environment.nearWaterFit,duskDirectionalMix:doc.environment.duskDirectionalReflectionMix??0,detailedEdgeRange:doc.railDetail?.version>=2?[doc.railDetail.rangeZ,...(doc.railDetail.segments??[]).map(s=>s.rangeZ)]:null});await waterLayer.update(camera,0)}
  }
  if(doc.farPhotoDetail){
   detailLayer=new FarPhotoDetail({scene:detailScene,meta:doc.farPhotoDetail,origin,read});await detailLayer.update(camera);el('farDetail').disabled=false;
  }
  if(doc.westPhotoSurfaces){westLayer=new WestPhotoSurfaces({scene,meta:doc.westPhotoSurfaces,origin,read});await westLayer.update(camera);el('westPhoto').disabled=false;el('westPhoto').checked=!!doc.westPhotoSurfaces.default;}
  if(doc.nightFacadeAtlas&&westLayer){await westLayer.prepareNightAtlas(doc.nightFacadeAtlas);el('nightAtlas').disabled=false;el('nightAtlas').checked=!!doc.nightFacadeAtlas.default;}
  if(doc.longitudinalPhoto?.length||doc.dayEastPhotoSurfaces||doc.directDayPhotoSurfaces||doc.daySkylineBacking){const meta=[...(doc.longitudinalPhoto??[]),...(doc.dayEastPhotoSurfaces?[doc.dayEastPhotoSurfaces]:[]),...(doc.directDayPhotoSurfaces?[doc.directDayPhotoSurfaces]:[]),...(doc.daySkylineBacking?[doc.daySkylineBacking]:[])];longitudinalLayers=meta.map(meta=>new WestPhotoSurfaces({scene,meta,origin,read}));await updateLongitudinal(camera)}
  if(doc.eastPhotoSurfaces){eastLayer=new WestPhotoSurfaces({scene,meta:doc.eastPhotoSurfaces,origin,read});await eastLayer.update(camera);el('eastPhoto').disabled=false;el('eastPhoto').checked=!!doc.eastPhotoSurfaces.default;}
  if(doc.ownerWestDay){ownerWestDay=new OwnerWestDay({scene,meta:doc.ownerWestDay,origin,read});el('ownerWestDay').disabled=false;el('ownerWestDay').checked=!!doc.ownerWestDay.default;}
  if(doc.historicConsensus){historicConsensus=new HistoricConsensus({scene,meta:doc.historicConsensus,origin,read});await historicConsensus.prepare();await stream?.setHistoricOverride(!!doc.historicConsensus.default,camera.position.z+origin.z);el('historicConsensus').disabled=false;el('historicConsensus').checked=!!doc.historicConsensus.default;}
  if(doc.historicTimeFacades){historicLayer=new HistoricTimeFacades({scene,meta:doc.historicTimeFacades,origin,read});el('historicFacade').disabled=false;el('historicFacade').checked=!!doc.historicTimeFacades.default;}
  if(doc.westBorder){const st=await readTexture(read,doc.fixtures.stoneFile,{repeat:true});const hf=doc.westBorder.hedgeFaceFile?await readTexture(read,doc.westBorder.hedgeFaceFile,{repeat:true}):null,ht=doc.westBorder.hedgeTopFile?await readTexture(read,doc.westBorder.hedgeTopFile,{repeat:true}):null;const lower=doc.westBorder.lowerStreetAtlas?await readTexture(read,doc.westBorder.lowerStreetAtlas.file):null;westBorder=createWestBorder({scene,origin,profile:doc.westBorder,stone:st,hedgeFace:hf,hedgeTop:ht,lowerStreet:lower});westBorder.setEnabled(doc.westBorder.default===true);westBorder.setMode('dusk');el('westBorder').disabled=false;el('westBorder').checked=!!doc.westBorder.default;}
  if(doc.floorFallbackFile)fallbackFloor=createFallbackFloor(await readTexture(read,doc.floorFallbackFile),origin);
  if(doc.fixtures?.enabled){
   const stone=await readTexture(read,doc.fixtures.stoneFile,{repeat:true}),seawall=doc.fixtures.seawallFile?await readTexture(read,doc.fixtures.seawallFile,{repeat:true}):null;
   const railFront=doc.railDetail?await readTexture(read,doc.railDetail.stoneFrontFile):null,railCurb=doc.railDetail?await readTexture(read,doc.railDetail.stoneCurbFile,{repeat:true}):null,railBin=doc.railDetail?.bin?await readTexture(read,doc.railDetail.bin.frontFile):null;
   const benchTop=doc.benchDetail?await readTexture(read,doc.benchDetail.topFile):null,benchFront=doc.benchDetail?await readTexture(read,doc.benchDetail.frontFile):null;
   fixturesLayer=createRouteFixtures({scene,origin,stone,seawall,railFront,railCurb,railBin,benchDetail:doc.benchDetail,benchTop,benchFront,zmin:Math.max(routeZ[0],path[0].z+origin.z-12),zmax:Math.min(routeZ[1],path.at(-1).z+origin.z+12)});
  }
  if(doc.eastFacadeLandmarks)eastFacadeLandmark=await createPearlLandmark({scene,origin,read,meta:doc.eastFacadeLandmarks});await eastFacadeLandmark?.update(camera);
  if(doc.nightFacadeLandmarks)nightFacadeLandmark=await createPearlLandmark({scene,origin,read,meta:doc.nightFacadeLandmarks});await nightFacadeLandmark?.update(camera);
  if(doc.upperLandmarks)upperLandmark=await createPearlLandmark({scene,origin,read,meta:doc.upperLandmarks});syncUpper('dusk');await upperLandmark?.update(camera);
  if(doc.pearlLandmark)pearlLandmark=await createPearlLandmark({scene,origin,read,meta:doc.pearlLandmark});syncPearl('dusk');await pearlLandmark?.update(camera);
  if(doc.foliageBacking){foliageBacking=await createFoliageBacking({scene,origin,read,meta:doc.foliageBacking});foliageBacking.setMode('dusk')}
  if(doc.routeContext){routeContext=createRouteContext({scene,origin,stone:await readTexture(read,doc.coherentPavement.stoneFile,{repeat:true}),wall:await readTexture(read,doc.fixtures.seawallFile,{repeat:true}),walkwayFill:doc.routeContext.fillWalkway===true?doc.westBorder:null,atlas:await Promise.all((doc.routeContext.atlas??[]).map(async q=>({...q,texture:await readTexture(read,q.file)})))});routeContext.setMode('dusk')}
  if(doc.crowd){try{crowdLayer=await createRouteCrowd({scene,renderer,origin,read,meta:doc.crowd});el('crowd').disabled=false;el('crowd').checked=!!doc.crowd.default;crowdLayer.update(camera,0)}catch(e){console.error('Crowd assets: '+e.message);el('crowd').disabled=true}}
  skyLayer?.update(camera);sceneLoadComplete=true;el('lightingMode').disabled=!doc.lightingVariants;status.textContent=doc.label??'Captured dusk scene loaded';
 }
}
el('folder').onchange=async e=>{try{status.textContent='Loading tile directory…';await loadFolder(e.target.files)}catch(err){status.textContent='Tile folder error: '+err.message;console.error(err)}};
// Ground completion uses the previously observed/filled atlas only under the
// actual promenade ribbon. Native observed tiles render above it.
function createFallbackFloor(tex,o){
 const g=groundRoute.ground,[xmin,zmin,xmax,zmax]=g.boundsXZ,P=[],UV=[],I=[],N=Math.ceil((zmax-zmin)/.5);
 const M=36;for(let i=0;i<=N;i++){const z=THREE.MathUtils.lerp(zmin,zmax,i/N);const a=Math.max(xmin,centerX(z)-12),b=edgeX(z)+.08;for(let j=0;j<=M;j++){const x=THREE.MathUtils.lerp(a,b,j/M);P.push(x-o.x,groundY(x,z)-.008-o.y,z-o.z);UV.push((x-xmin)/(xmax-xmin),1-(z-zmin)/(zmax-zmin));if(i<N&&j<M){let k=i*(M+1)+j;I.push(k,k+M+1,k+1,k+1,k+M+1,k+M+2)}}}
 const geo=new THREE.BufferGeometry();geo.setAttribute('position',new THREE.Float32BufferAttribute(P,3));geo.setAttribute('uv',new THREE.Float32BufferAttribute(UV,2));geo.setIndex(I);
 applyGroundLampLight(geo,o,null);const mesh=new THREE.Mesh(geo,new THREE.MeshBasicMaterial({map:tex,vertexColors:true,side:THREE.DoubleSide,toneMapped:false}));mesh.renderOrder=-11;scene.add(mesh);return {setTint(t,fit=null){applyGroundLampLight(geo,o,fit);mesh.material.color.setRGB(...(fit?[1,1,1]:(t??[1,1,1])))},dispose(){scene.remove(mesh);geo.dispose();mesh.material.dispose();tex.dispose();tex.userData.bitmap?.close()}};
}
function clearEnvironment(){nightFacadeLandmark?.dispose();nightFacadeLandmark=null;eastFacadeLandmark?.dispose();eastFacadeLandmark=null;upperLandmark?.dispose();upperLandmark=null;pearlLandmark?.dispose();pearlLandmark=null;foliageBacking?.dispose();foliageBacking=null;routeContext?.dispose();routeContext=null;longitudinalLayers.forEach(l=>l.dispose());longitudinalLayers=[];overcastDay=false;el('overcastDay').disabled=true;el('overcastDay').checked=false;historicConsensus?.dispose();historicConsensus=null;el('historicConsensus').disabled=true;el('historicConsensus').checked=false;el('nightAtlas').disabled=true;el('nightAtlas').checked=false;ownerWestDay?.dispose();ownerWestDay=null;el('ownerWestDay').disabled=true;el('ownerWestDay').checked=false;historicLayer?.dispose();historicLayer=null;el('historicFacade').disabled=true;el('historicFacade').checked=false;eastLayer?.dispose();eastLayer=null;el('eastPhoto').disabled=true;el('eastPhoto').checked=false;westLayer?.dispose();westLayer=null;westBorder?.dispose();westBorder=null;el('westPhoto').disabled=true;el('westBorder').disabled=true;el('westPhoto').checked=false;el('westBorder').checked=false;crowdLayer?.dispose();crowdLayer=null;el('crowd').checked=false;el('crowd').disabled=true;sceneLoadComplete=false;lightingMode='dusk';el('lightingMode').value='dusk';el('lightingMode').disabled=true;sceneRead=null;detailLayer?.dispose();detailLayer=null;detailEnabled=false;el('farDetail').checked=false;el('farDetail').disabled=true;waterLayer?.dispose();waterLayer=null;skyLayer?.dispose();skyLayer=null;fixturesLayer?.dispose();fixturesLayer=null;fallbackFloor?.dispose();fallbackFloor=null;sceneMeta=null;setRailDetail(null)}
// Optional fitted pavement, single pilot or full route tile manifest.
let groundStream=null;
function clearAtlas(){groundStream?.dispose();groundStream=null;el('coherentGround').checked=false;el('coherentGround').disabled=true}
async function loadAtlas(files){
 const index=new Map(Array.from(files).map(f=>[f.name,f]));const mf=index.get('manifest.json')??index.get('ground-manifest.json');
 if(!mf)throw Error('Choose the observed pavement folder containing its manifest');
 const meta=JSON.parse(await mf.text());clearAtlas();
 groundStream=new GroundTileStream({scene,meta,origin,read:async n=>{const f=index.get(n);if(!f)throw Error('Missing ground tile '+n);return f},maxNear:4,onChange:st=>status.textContent=st.resident+' observed pavement tile(s) loaded'});
 await groundStream.update(camera.position.z+origin.z);
}
el('atlas').onchange=async e=>{try{await loadAtlas(e.target.files)}catch(err){status.textContent='Pavement failed: '+err.message;console.error(err)}};
views.onchange=()=>pose(pilot.views.find(v=>v.name===views.value));
el('reset').onclick=()=>sceneMeta?setStation(Number(station.value)):pose(selected);
el('start').onclick=()=>{clampToPath(camera.position);renderer.domElement.requestPointerLock?.()};
document.addEventListener('pointerlockchange',()=>{const active=document.pointerLockElement===renderer.domElement;el('panel').classList.toggle('hidden',active);el('walkHint').hidden=!active;if(!active)keys.clear();});
const keys=new Set();window.addEventListener('keydown',e=>{if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.code)){keys.add(e.code);e.preventDefault()}});window.addEventListener('keyup',e=>keys.delete(e.code));window.addEventListener('blur',()=>keys.clear());
document.addEventListener('mousemove',e=>{if(document.pointerLockElement!==renderer.domElement)return;const eu=new THREE.Euler().setFromQuaternion(camera.quaternion,'YXZ');eu.y-=e.movementX*.002;eu.x=THREE.MathUtils.clamp(eu.x-e.movementY*.002,-1.4,1.4);eu.z=0;camera.quaternion.setFromEuler(eu)});
function eyeY(x,z){
 const g=groundRoute.ground;const gx=x+origin.x,gz=z+origin.z;let [a,b,c]=g.planeYXZ;let y=a*gx+b*gz+c;
 for(const band of g.planeBands??[]){const [a,b,c]=band.planeYXZ;const [l,h]=band.blendZ;y=THREE.MathUtils.lerp(y,a*gx+b*gz+c,THREE.MathUtils.smoothstep(gz,l,h))}
 return y+1.7-origin.y;
}
function walkBoundsAt(z){
 const gz=THREE.MathUtils.clamp(z+origin.z,path[0].z+origin.z,path.at(-1).z+origin.z);
 const center=centerX(gz),nodes=sceneMeta?.westBorder?.nodes??[];
 let off=-4.0;if(nodes.length){let j=0;while(j<nodes.length-2&&nodes[j+1].zM<gz)j++;const a=nodes[j],b=nodes[Math.min(j+1,nodes.length-1)],t=THREE.MathUtils.clamp((gz-a.zM)/Math.max(.001,b.zM-a.zM),0,1);off=THREE.MathUtils.lerp(a.smoothOffsetM,b.smoothOffsetM,t)}
 // Keep a bounded near-capture corridor; measurements of the modeled railing
 // and planted edge guide collision. Do not extend past the captured endpoints.
 const lo=Math.max(center-3.2,center+off+.35),hi=Math.min(center+3.2,railCollisionX(gz)-.72);
 return {z:gz-origin.z,lo:Math.min(lo,hi)-origin.x,hi:Math.max(lo,hi)-origin.x,center:center-origin.x,rail:edgeX(gz)-origin.x,west:center+off-origin.x};
}
function clampToPath(p){
 if(sceneMeta?.splat&&path.length>1){const b=walkBoundsAt(p.z);p.z=b.z;p.x=THREE.MathUtils.clamp(p.x,b.lo,b.hi);p.y=eyeY(p.x,p.z);return}
 let best=null,dist=Infinity;
 for(let i=1;i<path.length;i++){const a=path[i-1],b=path[i],d=b.clone().sub(a);d.y=0;const delta=p.clone().sub(a);delta.y=0;const t=THREE.MathUtils.clamp(delta.dot(d)/Math.max(1e-8,d.lengthSq()),0,1);const c=a.clone().lerp(b,t);const dd=(p.x-c.x)**2+(p.z-c.z)**2;if(dd<dist){dist=dd;best=c}}
 if(best){if(dist>1.5**2){const k=1.5/Math.sqrt(dist);p.x=best.x+(p.x-best.x)*k;p.z=best.z+(p.z-best.z)*k}p.y=eyeY(p.x,p.z)}
}
async function setSceneLighting(mode){
 if(!sceneLoadComplete||!sceneMeta?.lightingVariants||!sceneRead||!['dusk','day','night'].includes(mode))return;
 if(mode===lightingMode)return;
 const v=sceneMeta.lightingVariants[mode];displayRGB=!!v?.displayRGB;const skyFile=mode==='day'&&overcastDay&&sceneMeta.environment.overcastDaySky?sceneMeta.environment.overcastDaySky.file:(v?.skyFile??sceneMeta.environment.skyFile);
 el('lightingMode').disabled=true;
 try{
  const tex=await readTexture(sceneRead,skyFile),old=skyLayer;skyLayer=createSky(scene,tex);skyLayer.update(camera);await waterLayer?.setLighting(mode,tex,v?.waterTint,v?.reflectionProbes,v?.reflectionFit,(mode==='day'&&!overcastDay?v?.sunnyWater??v?.waterAppearance:v?.waterAppearance),mode==='day'&&!overcastDay?v?.sunnyWater:null);await waterLayer?.update(camera,0);old?.dispose();
  foliageBacking?.setMode(mode);routeContext?.setMode(mode);groundStream?.setTint(v?.groundTint,v?.groundLampFit);await groundStream?.setGroundMode(mode,camera.position.z+origin.z);fallbackFloor?.setTint(v?.groundTint,v?.groundLampFit);fixturesLayer?.setLighting(mode,v?.nearTint);crowdLayer?.setLighting(mode);
  const detailMeta=mode==='dusk'?sceneMeta.farPhotoDetail:v?.farPhotoDetail;
  detailLayer?.dispose();detailLayer=null;
  if(detailMeta){detailLayer=new FarPhotoDetail({scene:detailScene,meta:detailMeta,origin,read:sceneRead});await detailLayer.update(camera);}
  if(v?.defaultPhotoDetail!==undefined)el('farDetail').checked=!!v.defaultPhotoDetail;detailEnabled=!!detailMeta&&el('farDetail').checked;el('farDetail').disabled=!detailMeta;
  await stream?.setLighting(mode,v?.farFile,v?.nearTint,camera.position.z+origin.z);
  historicConsensus?.setMode(mode);ownerWestDay?.setMode(mode);await ownerWestDay?.update(camera);await historicLayer?.setMode(mode);eastLayer?.setMode(mode);await eastLayer?.update(camera);westLayer?.setMode(mode);await westLayer?.update(camera);westBorder?.setMode(mode);longitudinalLayers.forEach(l=>l.setMode(mode));await updateLongitudinal(camera);lightingMode=mode;syncPearl(mode);syncUpper(mode);eastFacadeLandmark?.setMode(mode,overcastDay);nightFacadeLandmark?.setMode(mode,overcastDay);await Promise.all([pearlLandmark?.update(camera),upperLandmark?.update(camera),eastFacadeLandmark?.update(camera),nightFacadeLandmark?.update(camera)]);el('lightingMode').value=mode;status.textContent=mode==='dusk'?'Actual dusk capture (provisional geometry)':mode==='day'?'Daylight study: photographic skyline, inferred sky and geometry':'Night study: photographic skyline, fitted lamp and river lighting';
 }finally{el('lightingMode').disabled=false;}
}
async function setOvercastDay(enabled){
 overcastDay=!!enabled;el('overcastDay').checked=overcastDay;syncPearl(lightingMode);await pearlLandmark?.update(camera);
 if(lightingMode!=='day'||!sceneMeta?.environment?.overcastDaySky||!sceneRead)return;
 const v=sceneMeta.lightingVariants.day;const name=overcastDay?sceneMeta.environment.overcastDaySky.file:v.skyFile;
 const tex=await readTexture(sceneRead,name),old=skyLayer;skyLayer=createSky(scene,tex);skyLayer.update(camera);if(waterLayer){if(v.sunnyWater){await waterLayer.setLighting('day',tex,v.waterTint,v.reflectionProbes,v.reflectionFit,overcastDay?v.waterAppearance:v.sunnyWater,overcastDay?null:v.sunnyWater);await waterLayer.update(camera,0)}else waterLayer.uniforms.skyTex.value=tex;}old?.dispose();
}
el('overcastDay').onchange=()=>setOvercastDay(el('overcastDay').checked).catch(e=>{status.textContent='Day sky: '+e.message});
el('lightingMode').onchange=()=>setSceneLighting(el('lightingMode').value).catch(e=>{status.textContent='Lighting switch failed: '+e.message;console.error(e)});

el('nightAtlas').onchange=()=>westLayer?.setNightAtlas(el('nightAtlas').checked);
el('ownerWestDay').onchange=async()=>{ownerWestDay?.setEnabled(el('ownerWestDay').checked);await ownerWestDay?.update(camera)};
el('historicConsensus').onchange=async()=>{const enabled=el('historicConsensus').checked;await stream?.setHistoricOverride(enabled,camera.position.z+origin.z);historicConsensus?.setEnabled(enabled)};
el('historicFacade').onchange=async()=>{await historicLayer?.setEnabled(el('historicFacade').checked)};
el('eastPhoto').onchange=async()=>{eastLayer?.setEnabled(el('eastPhoto').checked);await eastLayer?.update(camera)};
el('westPhoto').onchange=async()=>{westLayer?.setEnabled(el('westPhoto').checked);await westLayer?.update(camera)};el('westBorder').onchange=()=>westBorder?.setEnabled(el('westBorder').checked);
el('farDetail').onchange=()=>{detailEnabled=el('farDetail').checked};
el('crowd').onchange=()=>{crowdLayer?.setEnabled(el('crowd').checked);crowdLayer?.update(camera,0)};
el('coherentGround').onchange=()=>groundStream?.setCoherent(el('coherentGround').checked,camera.position.z+origin.z).catch(e=>{status.textContent=e.message});
function drawScene(){crowdLayer?.update(camera,0);renderer.render(scene,camera);if(detailEnabled&&detailLayer?.stats().ready){renderer.autoClear=false;renderer.clearStencil();renderer.render(detailScene,camera);renderer.autoClear=true}}
let last=performance.now();
function tick(){const now=performance.now(),dt=Math.min(.05,(now-last)/1000);last=now;
 if((model||stream)&&keys.size){let dir=new THREE.Vector3(0,0,-1).applyQuaternion(camera.quaternion);dir.y=0;dir.normalize();const right=new THREE.Vector3(-dir.z,0,dir.x);
 const v=new THREE.Vector3();if(keys.has('KeyW')||keys.has('ArrowUp'))v.add(dir);if(keys.has('KeyS')||keys.has('ArrowDown'))v.sub(dir);if(keys.has('KeyD')||keys.has('ArrowRight'))v.add(right);if(keys.has('KeyA')||keys.has('ArrowLeft'))v.sub(right);if(v.lengthSq()){camera.position.add(v.normalize().multiplyScalar(2*dt));clampToPath(camera.position)}}
 if(stream)stream.update(camera.position.z+origin.z).catch(e=>{status.textContent='Tile load failed: '+e.message;console.error(e)});
 if(groundStream)groundStream.update(camera.position.z+origin.z).catch(e=>{status.textContent='Ground load failed: '+e.message;console.error(e)});
 skyLayer?.update(camera);if(waterLayer)waterLayer.update(camera,now*.001).catch(e=>{status.textContent='Water load failed: '+e.message;console.error(e)});
 if(longitudinalLayers.length)updateLongitudinal(camera).catch(e=>{status.textContent='Longitudinal surface: '+e.message;console.error(e)});
 if(eastLayer)eastLayer.update(camera).catch(e=>{status.textContent='East surface: '+e.message;console.error(e)});
 if(westLayer)westLayer.update(camera).catch(e=>{status.textContent='West surface: '+e.message;console.error(e)});
 if(ownerWestDay)ownerWestDay.update(camera).catch(e=>{status.textContent='Day facade: '+e.message;console.error(e)});
 if(detailLayer)detailLayer.update(camera).catch(e=>{status.textContent='Detail layer: '+e.message;console.error(e)});crowdLayer?.update(camera,dt);updateProgress();drawScene();
}
renderer.setAnimationLoop(tick);
// Deterministic diagnostic API for actual independent camera comparisons.
window.bundQuality={pose:(name,offset)=>pose(pilot.views.find(v=>v.name===name),offset),
 softwareDiagnostic:()=>{spark.autoUpdate=false;spark.flushAfterGenerate=true;spark.flushAfterRead=true;spark.renderSize.set(diagnosticSize,diagnosticSize);const sync=renderer.readRenderTargetPixels.bind(renderer);renderer.readRenderTargetPixelsAsync=(...args)=>{sync(...args);return Promise.resolve(args[5])}}, settleSplat:async()=>{await spark.update({scene,camera});return {active:spark.activeSplats,display:spark.display.numSplats,current:spark.current.numSplats,sorting:spark.sorting,dirty:spark.sortDirty,displayVersion:spark.display.mappingVersion,currentVersion:spark.current.mappingVersion}}, splatStatus:()=>({active:spark.activeSplats,display:spark.display.numSplats,current:spark.current.numSplats,sorting:spark.sorting,dirty:spark.sortDirty,displayVersion:spark.display.mappingVersion,currentVersion:spark.current.mappingVersion}), setDiagnostic:(size=512)=>{renderer.setAnimationLoop(null);square=true;diagnosticSize=Math.max(128,Math.min(1024,size|0));resize();renderer.domElement.style.width=diagnosticSize+'px';renderer.domElement.style.height=diagnosticSize+'px';el('panel').classList.add('hidden');el('credits').style.display='none'},
 atlasReady:()=>!!groundStream&&groundStream.stats().resident>0, atlasVisible:(v)=>groundStream?.setVisible(v), groundStats:()=>groundStream?.stats(), ready:()=>!!model||!!stream&&stream.stats().points>0, position:()=>camera.position.toArray(), walkBoundsAt:z=>walkBoundsAt(z),clampWalkPosition:p=>{const v=new THREE.Vector3(...p);clampToPath(v);return v.toArray()}, count:()=>stream?.stats().points??model?.extSplats?.numSplats??model?.packedSplats?.numSplats??0,
 poseCalibrated:(v,fov)=>{pose(v);camera.fov=fov;camera.updateProjectionMatrix();return Promise.all([stream?.update(camera.position.z+origin.z),groundStream?.update(camera.position.z+origin.z),waterLayer?.update(camera,0),detailLayer?.update(camera),westLayer?.update(camera),eastLayer?.update(camera),ownerWestDay?.update(camera),updateLongitudinal(camera)])},station:(i)=>setStation(i), routePath:()=>path.map(p=>p.toArray()),routeDistances:()=>routeDistances.slice(),tileStats:()=>stream?.stats(), sceneStats:()=>({loaded:!!sceneMeta&&sceneLoadComplete,lightingMode,photoDetail:detailLayer?.stats(),water:waterLayer?.stats(),sky:!!skyLayer,fixtures:fixturesLayer?.stats(),ground:groundStream?.stats(),crowd:crowdLayer?.stats(),westPhoto:westLayer?.stats(),eastPhoto:eastLayer?.stats(),historicFacades:historicLayer?.stats(),historicConsensus:historicConsensus?.stats(),ownerWestDay:ownerWestDay?.stats(),westBorder:westBorder?.stats(),routeContext:routeContext?.stats(),foliageBacking:foliageBacking?.stats(),pearlLandmark:pearlLandmark?.stats(),upperLandmark:upperLandmark?.stats(),eastFacadeLandmark:eastFacadeLandmark?.stats(),nightFacadeLandmark:nightFacadeLandmark?.stats(),longitudinalPhoto:longitudinalLayers.map(l=>l.stats())}), eyeY, setPosition:(p)=>{camera.position.set(...p);camera.updateMatrixWorld(true);skyLayer?.update(camera);return Promise.all([stream?.update(camera.position.z+origin.z),groundStream?.update(camera.position.z+origin.z),waterLayer?.update(camera,0),detailLayer?.update(camera),westLayer?.update(camera),eastLayer?.update(camera),ownerWestDay?.update(camera),updateLongitudinal(camera)])},
 setOvercastDay:async v=>setOvercastDay(v),setNearWaterFit:v=>waterLayer?.setNearWaterFit(v),setHistoricConsensus:async v=>{await stream?.setHistoricOverride(v,camera.position.z+origin.z);historicConsensus?.setEnabled(v);el('historicConsensus').checked=!!v},setNightAtlas:v=>{westLayer?.setNightAtlas(v);el('nightAtlas').checked=!!v},setOwnerWestDay:async v=>{ownerWestDay?.setEnabled(v);await ownerWestDay?.update(camera);el('ownerWestDay').checked=!!v},setHistoric:async v=>{await historicLayer?.setEnabled(v)},setLongitudinalPhoto:async v=>{longitudinalLayers.forEach(l=>l.setEnabled(v));await updateLongitudinal(camera)},setEastPhoto:async v=>{eastLayer?.setEnabled(v);await eastLayer?.update(camera)},setWestPhoto:async v=>{westLayer?.setEnabled(v);await westLayer?.update(camera)},setWestBorder:v=>westBorder?.setEnabled(v),setLowerStreet:v=>westBorder?.setLowerStreet(v),sorted:()=>!spark.sorting&&!spark.sortDirty, setLighting:mode=>setSceneLighting(mode),setDisplayRGB:v=>{displayRGB=!!v},setMultiPhotoFill:v=>detailLayer?.setMultiSource(v),setCrowd:v=>{crowdLayer?.setEnabled(v);el('crowd').checked=v;crowdLayer?.update(camera,0)},advanceCrowd:dt=>crowdLayer?.update(camera,dt),setCoherentGround:async v=>{await groundStream?.setCoherent(v,camera.position.z+origin.z);el('coherentGround').checked=v},setPhotoDetail:(v)=>{detailEnabled=!!detailLayer&&!!v;el('farDetail').checked=detailEnabled},render:()=>{skyLayer?.update(camera);drawScene()}, tick, snapshot:()=>renderer.domElement.toDataURL("image/png")};
