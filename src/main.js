import {measuredWallWeight,connectedSectionFraction,ownerNorthWallWeight} from './connectedWallProfile.js';
import {buildConnectedWallSurface} from './connectedWallSurface.js';
import {buildRoadsidePlanters} from './roadsidePlanters.js';
import {walkElevationPlaza} from './elevationNavigation.js';
import {waterfrontHeight,railHeight,elevationStudy,accessPath,connectedRailHeight,connectedWaterfrontHeight} from './waterfrontElevation.js';
import {buildElevationTerrain,raiseProps,loadSeawallMaterials,loadElevationLandscape} from './elevationGeometry.js';
import {loadSignalTower} from './gutzlaffTower.js';
import {assetUrl} from './assets.js';
import * as THREE from 'three';
import { Sky } from 'three/addons/objects/Sky.js';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { Water } from 'three/addons/objects/Water.js';
import { walk,walkPlaza,walkCustoms,walkLion,bounds } from './navigation.js';
import { shoreline, map, center, promenade, promenadeData, plazaContains } from './geography.js';
import { buildCity } from './city.js';
import {loadBundCenterTexture} from './bundCenter.js';
import {centralRowKeys} from './centralRow.js';
import {buildTerraces,addRailContactShadows} from './terraces.js';
import {buildFlowerWalk,flowerLimits,walkFlower,flowerDeckHeight,flowerHeightAt} from './flowerWalk.js';
import {buildNorthDeck,northDeckIntervals,walkNorthDeck,northDeckElevation,northSteps} from './northDeck.js';
import {walkCaptured,capturedPathStats} from './capturedStreetWalk.js';
import {pbrMaterial} from './materials.js';
import {buildStreet} from './streetscape.js';
import {loadPromenadeArchitecture,promenadeArchitectureStats} from './promenadeArchitecture.js';
import {loadWaterfrontMaterials,buildWaterfrontRail,waterfrontLayout,waterfrontLampPositions} from './waterfrontDetails.js';
import {buildPromenadeGround} from './promenadeGround.js';
import {buildPhotoPlanters} from './photoPlanters.js';
import {createTraffic} from './traffic.js';
import {createVisitors} from './visitors.js';
import {createWalkingCrowd} from './walkingCrowd.js';
import {referenceViews,applyReference} from './referenceViews.js';
import {addNightLighting} from './nightLighting.js';
import {adaptiveScale,reflectionDue} from './quality.js';
import {makeWaveNormalData} from './waterNormals.js';
import './style.css';

const params=new URLSearchParams(location.search);
if(['panoramaStudy','neuralStudy','videoWalkStudy','lionStudy','aerialStudy','trackStudy','mapillaryStudy','mapillaryCorridor','mapillaryPilot','mapillaryGaussian','mapillaryRoute'].some(k=>params.get(k)==='1'))for(const id of ['owner-layer','owner-skyline','mapillary-study','mapillary-corridor','mapillary-pilot','mapillary-gaussian','mapillary-gaussian360','mapillary-route'])document.getElementById(id).hidden=true;
if(params.get('mapillaryRoute')==='1'){await import('./mapillaryRoute.js');}else if(params.get('mapillaryGaussian')==='1'){await import('./mapillaryGaussian.js');}else if(params.get('mapillaryPilot')==='1'){await import('./mapillaryPilot.js');}else if(params.get('mapillaryCorridor')==='1'){await import('./mapillaryCorridor.js');}else if(params.get('mapillaryStudy')==='1'){await import('./mapillaryStudy.js');}else if(params.get('panoramaStudy')==='1'){await import('./panoramaStudy.js');}else if(params.get('neuralStudy')==='1'){await import('./neuralRowStudy.js');}else if(params.get('videoWalkStudy')==='1'){await import('./videoWalkStudy.js');}else if(params.get('lionStudy')==='1'){await import('./lionStudy.js');}else if(params.get('aerialStudy')==='1'){await import('./aerialStudy.js');}else if(params.get('trackStudy')==='1'){await import('./connectedTrackStudy.js');}else{

const referenceName=params.get('reference');
const reference=referenceViews[referenceName];
const capture=params.has('capture')||!!reference;
const realism=params.get('realism')==='1';
const quality=params.get('quality')==='high'||(realism&&capture&&params.get('quality')!=='low')?'high':capture||params.get('quality')==='low'?'low':'auto';
const low=quality==='low';
const night=params.get('weather')==='night';
const detailedStreet=params.get('streetscape')!=='off';
const photoWaterfront=detailedStreet&&realism&&params.get('photoWaterfront')!=='off';
const photoPlanters=realism&&detailedStreet&&params.get('photoPlanters')!=='off';
const geographicSkyline=params.get('geoSkyline')==='1';
const ownerLayer=params.get('ownerLayer')==='1'&&!night;
const ownerSkyline=params.get('ownerSkyline')==='1'&&!night&&!ownerLayer;
const photoSkyline=ownerLayer||!ownerSkyline&&(params.get('skylineCapture')==='1'||(realism&&params.get('skylineCapture')!=='0'));
const stereoSkyline=photoSkyline&&(params.get('skylineStereo')==='1'||(realism&&params.get('skylineStereo')!=='0'));
const julySkyline=photoSkyline&&params.get('skylineJuly')==='1'&&!night;
const capturedFacade=night&&params.get('capturedFacade')==='1';
const denseCapture=capturedFacade&&params.get('captureDense')==='1';
const correctedOverlay=params.get('correctedOverlay')==='1'&&!night;
const northDeckClose=params.get('northDeck')==='1';
const northDeckSurface=params.get('northDeckSurface')!=='off';
const connectedElevation=params.get('elevation')==='connected';
const elevationPreview=(connectedElevation||params.get('elevation')==='1')&&!northDeckClose&&params.get('correctedOverlay')!=='1'&&params.get('flowerClose')!=='1'&&params.get('customsClose')!=='1'&&params.get('lionClose')!=='1';
const kartaWall=params.get('kartaWall')!=='off';
const height=elevationPreview?(connectedElevation?connectedWaterfrontHeight:waterfrontHeight):(x,z)=>params.get('flowerClose')==='1'?flowerHeightAt(x,z,kartaWall):0;
const raisedNorthDeck=realism&&northDeckSurface&&params.get('flatDeck')!=='1';
let correctedOverlayVisible=params.get('overlay')!=='off';
const flowerClose=params.get('flowerClose')==='1'&&!night&&!correctedOverlay;
const plaza=params.get('plaza')==='1'&&!flowerClose;
const customsClose=params.get('customsClose')==='1'&&!night;
const videoOverlay=customsClose&&params.get('videoWalkOverlay')==='1'&&!correctedOverlay;
const lionClose=params.get('lionClose')==='1';
const southLion=params.get('southLion')==='1';
const sunny=params.get('weather')==='sunny'||julySkyline||ownerSkyline||ownerLayer;
const overcast=!night&&!sunny&&params.get('weather')!=='clear';
const scene=new THREE.Scene();
scene.fog=new THREE.FogExp2(night?0x141a2a:sunny?0xacc7d8:reference?0xb9b9bd:0xb9c9cd,night?.00032:.00042);
const camera=new THREE.PerspectiveCamera(67,innerWidth/innerHeight,.08,3500);
camera.rotation.order='YXZ'; camera.position.set(shoreline(0)[0]-9,1.68,0);camera.rotation.y=-Math.PI/2;
const renderer=new THREE.WebGLRenderer({antialias:true});
const maximumScale=low?1:Math.min(devicePixelRatio,1.6);
let renderScale=maximumScale;renderer.setPixelRatio(renderScale);renderer.setSize(innerWidth,innerHeight);
renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=.88;
renderer.shadowMap.enabled=!low;renderer.shadowMap.type=THREE.PCFShadowMap;renderer.shadowMap.autoUpdate=false;renderer.shadowMap.needsUpdate=!low;
document.querySelector('#view').append(renderer.domElement);
const sun=(sunny?new THREE.Vector3(.4221,.853,.3071):new THREE.Vector3(.66,.67,-.25)).normalize();
const sky=new Sky();sky.scale.setScalar(2900);scene.add(sky);
if(night){
 const [hdr,bg]=await Promise.all([new HDRLoader().loadAsync(assetUrl('sky/shanghai-night.hdr')),new THREE.TextureLoader().loadAsync(assetUrl(photoSkyline?'panorama/pudong-night-sky.webp':'sky/night-backdrop.webp'))]);hdr.mapping=THREE.EquirectangularReflectionMapping;bg.mapping=THREE.EquirectangularReflectionMapping;bg.colorSpace=THREE.SRGBColorSpace;scene.environment=hdr;scene.environmentIntensity=1;scene.background=bg;sky.visible=false;renderer.toneMappingExposure=1.05;
}else if(sunny){
 const [hdr,bg]=await Promise.all([new HDRLoader().loadAsync(assetUrl('sky/sunny.hdr')),new THREE.TextureLoader().loadAsync(assetUrl(ownerLayer?'owner-skyline/clear-sky.webp':julySkyline?'panorama/pudong-july-sky.webp':'sky/sunny.webp'))]);hdr.mapping=THREE.EquirectangularReflectionMapping;bg.mapping=THREE.EquirectangularReflectionMapping;bg.colorSpace=THREE.SRGBColorSpace;scene.environment=hdr;scene.environmentIntensity=1.15;scene.background=bg;scene.backgroundIntensity=julySkyline?1:.95;sky.visible=false;
}else if(overcast){
 const [hdr,backdrop]=await Promise.all([new HDRLoader().loadAsync(assetUrl('sky/overcast.hdr')),new THREE.TextureLoader().loadAsync(assetUrl(realism&&params.get('photoClouds')!=='off'?'sky/promenade-clouds.webp':'sky/overcast.webp'))]);
 hdr.mapping=THREE.EquirectangularReflectionMapping;backdrop.mapping=THREE.EquirectangularReflectionMapping;backdrop.colorSpace=THREE.SRGBColorSpace;
 scene.environment=hdr;scene.environmentIntensity=1.35;scene.background=backdrop;scene.backgroundIntensity=.92;sky.visible=false;
 if(photoSkyline){scene.backgroundIntensity=.84;}
} else if(reference){sky.visible=false;scene.background=new THREE.Color(0xb9bac0);}
sky.material.uniforms.rayleigh.value=2;sky.material.uniforms.mieCoefficient.value=.014;sky.material.uniforms.mieDirectionalG.value=.8;sky.material.uniforms.sunPosition.value.copy(sun);
scene.add(new THREE.HemisphereLight(0xd7e8f5,0x8e7f6b,night?.1:overcast?.85:1.55));
const light=new THREE.DirectionalLight(0xffe7c9,2.7);light.position.copy(sun).multiplyScalar(130);if(night){light.intensity=.025;light.color.setHex(0xb5c9e9);}else if(overcast||(!sunny&&reference)){light.intensity=overcast?.9:1.3;light.color.setHex(0xe2e4ed);}light.castShadow=true;light.shadow.mapSize.set(quality==='high'?2048:1024,quality==='high'?2048:1024);Object.assign(light.shadow.camera,{left:-75,right:75,top:75,bottom:-75,near:1,far:260});light.shadow.bias=-.0003;scene.add(light,light.target);
const mat=(color,roughness=.84,metalness=0)=>new THREE.MeshStandardMaterial({color,roughness,metalness});
const stone=mat(0xb9aa91),sand=mat(0xc8bba7),trim=mat(0xd7c6a9),dark=mat(0x33444e,.45,.2),roof=mat(0x657d73,.55,.15),glass=mat(0x7f9fae,.28,.6),metal=mat(0x46575d,.47,.65),asphalt=mat(0x696f70),ground=mat(0x8a897c);
const cube=new THREE.BoxGeometry(1,1,1);
function box(x,y,z,w,h,d,m,shadow=false){const o=new THREE.Mesh(cube,m);o.position.set(x,y,z);o.scale.set(w,h,d);o.castShadow=shadow;o.receiveShadow=true;scene.add(o);return o;}
const [paving,road,landmarkStone]=await Promise.all([pbrMaterial('granite_tile_04',{color:detailedStreet?0xffffff:0xbfc8d3,normalStrength:detailedStreet?.38:.6}),pbrMaterial('asphalt_01',{normalStrength:.55}),pbrMaterial('sandstone_blocks_04',{color:0xd4d0c4,normalStrength:.48})]);
// Terrain is generated from the sampled Huangpu river boundary; river water
// lies behind the west and east ground meshes rather than crossing the pavement.
function strip(rows,lo,hi,y,m,local=false){
 const v=[],uv=[],ix=[];rows.forEach((r,i)=>{
  const [z,w,e]=r,a=lo(z,w,e),b=hi(z,w,e),k=i*2;
  v.push(a,y,z,b,y,z);if(local)uv.push(0,z,1,z);else uv.push(a/3,z/3,b/3,z/3);
  if(i)ix.push(k-2,k,k-1,k-1,k,k+1);
 });const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(v,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(ix);g.computeVertexNormals();let o=new THREE.Mesh(g,m);o.receiveShadow=true;scene.add(o);return o;
}
paving.map.repeat.set(1,1);paving.map.anisotropy=8;
if(detailedStreet&&!night){paving.emissiveMap=paving.map;paving.emissive.setHex(0xffffff);paving.emissiveIntensity=.055;}
strip(map.shoreline,()=>-1200,z=>promenade(z).roadWest,-.08,ground);
if(detailedStreet&&params.get('westSidewalk')!=='off'){
 const loader=new THREE.TextureLoader();
 const files=['facades/customs-sidewalk.webp','materials/bund-sidewalk-cobbles.webp','materials/bund-sidewalk-tactile.webp'];
 const tex=await Promise.all(files.map(f=>loader.loadAsync(assetUrl(f))));
 for(const t of tex){t.colorSpace=THREE.SRGBColorSpace;t.wrapS=t.wrapT=THREE.RepeatWrapping;t.anisotropy=8;}
 tex[0].repeat.set(2.5,2.5);tex[1].repeat.set(2.1,2.1);
 const westPaving=new THREE.MeshStandardMaterial({map:tex[0],color:0xe1e0dc,roughness:.9,normalMap:paving.normalMap,normalScale:new THREE.Vector2(.2,.2)});
 const cobbles=new THREE.MeshStandardMaterial({map:tex[1],color:0xe2e2df,roughness:.95,normalMap:road.normalMap,normalScale:new THREE.Vector2(.28,.28)});
 const tactile=new THREE.MeshStandardMaterial({map:tex[2],color:0xd8d8d2,roughness:.92});
 // March walk photographs verify this material pattern near Customs/HSBC;
 // repeating the same pattern along the nearby modeled frontage is an
 // illustrative material treatment, not a mapped pavement inventory.
 const rows=map.shoreline.filter(r=>r[0]>=72&&r[0]<=225);
 if(connectedElevation){const north=map.shoreline.filter(r=>r[0]>=-162&&r[0]<=-120);strip(north,z=>promenade(z).roadWest-28,z=>promenade(z).roadWest,-.035,westPaving);strip(north,z=>promenade(z).roadWest-1.7,z=>promenade(z).roadWest,-.022,cobbles);}
 strip(rows,z=>promenade(z).roadWest-17,z=>promenade(z).roadWest,-.035,westPaving);
 strip(rows,z=>promenade(z).roadWest-1.7,z=>promenade(z).roadWest,-.022,cobbles);
 strip(rows,z=>promenade(z).roadWest-3.05,z=>promenade(z).roadWest-2.36,-.018,tactile,true);
}

strip(map.shoreline,z=>promenade(z).roadWest,z=>promenade(z).roadEast,-.04,road);
if(!elevationPreview)strip(map.shoreline,z=>promenade(z).roadEast,z=>promenade(z).west,-.025,paving);
const waterfrontMaterials=photoWaterfront?await loadWaterfrontMaterials(night):null;
const elevationStats=elevationPreview?buildElevationTerrain(scene,waterfrontMaterials?.tile??paving,paving,landmarkStone,map.shoreline,params.get('wallPhoto')==='off'?null:await loadSeawallMaterials(),night,params.get('elevationPlants')==='off'?null:await loadElevationLandscape(),connectedElevation):null;
if(!elevationPreview)strip(map.shoreline,z=>promenade(z).west,(z,w)=>w,0,waterfrontMaterials?.tile??paving);
// OSM inner rings mark non-walkable islands; surface treatment is illustrative.
const islandMaterial=paving.clone();islandMaterial.color.setHex(0xa2ada8);
if(!elevationPreview)for(const {ring} of promenadeData.holes){
 const shape=new THREE.Shape(ring.map(([x,z])=>new THREE.Vector2(x,-z)));
 const geo=new THREE.ShapeGeometry(shape),pos=geo.attributes.position,uv=geo.attributes.uv;
 for(let i=0;i<uv.count;i++)uv.setXY(i,pos.getX(i)/3,-pos.getY(i)/3);
 const mesh=new THREE.Mesh(geo,islandMaterial);mesh.rotation.x=-Math.PI/2;mesh.position.y=.022;mesh.receiveShadow=true;scene.add(mesh);
}
strip(map.shoreline,(z,w,e)=>e,()=>2200,-.12,ground);
function instances(items,material){const mesh=new THREE.InstancedMesh(cube,material,items.length);const o=new THREE.Object3D();items.forEach(([x,y,z,w,h,d,angle=0],i)=>{o.position.set(x,y,z);o.scale.set(w,h,d);o.rotation.y=angle;o.updateMatrix();mesh.setMatrixAt(i,o.matrix)});mesh.receiveShadow=true;scene.add(mesh);return mesh;}
// Photo-informed authored detail: the promenade rail has masonry piers,
 // raked horizontal bars and a broad raised plinth; it is not a surveyed rail.
const rails=[],walls=[],piers=[],bands=[];
const railingStone=mat(detailedStreet?0xb3b0a9:0xa8a6a0,.87),bandMaterial=paving.clone();
if(detailedStreet){const t=await new THREE.TextureLoader().loadAsync(assetUrl('materials/bund-pier-photo.webp'));t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;railingStone.map=t;railingStone.color.setHex(0xd5d2ca);}
bandMaterial.color.setHex(detailedStreet?0x81827e:0x79858a);if(detailedStreet)bandMaterial.emissiveIntensity=.015;
if(!photoWaterfront)for(let z=-450;z<450;z+=3){
 const [a]=shoreline(z),[b]=shoreline(z+3),x=(a+b)/2-.65,angle=Math.atan2(b-a,3),d=Math.hypot(b-a,3);
 piers.push([a-.62,.43,z,.53,.86,.46,angle],[a-.62,.87,z,.60,.10,.54,angle]);
 piers.push([x,.07,z+1.5,.61,.14,d+.04,angle]);
 // The upper rail is riverward of the lower rail, echoing the photographed rake.
 for(let j=0;j<4;j++){const y=.20+j*.19;rails.push([x+.14-j*.08,y,z+1.5,.065,.065,d-.35,angle]);}
 rails.push([x-.14,.88,z+1.5,.10,.075,d-.35,angle]);
 for(let j=1;j<=2;j++){
  const p=z+j;rails.push([shoreline(p)[0]-.64,.44,p,.06,.70,.065,angle]);
 }
 walls.push([x+.52,-.5,z+1.5,.65,1.2,d+.10,angle]);
}
for(let z=-440;z<440;z+=photoWaterfront?waterfrontLayout.bandSpacing:12){
 const p=promenade(z),w=shoreline(z)[0],width=w-p.west;
 if(width>1&&!elevationPreview&&!(flowerClose&&z>=135&&z<=235))bands.push([(w+p.west)/2,.004,z,width,.008,photoWaterfront?waterfrontLayout.bandWidth:.75]);
}
const beforeRail=new Set(scene.children);
let photoWaterfrontStats=null;
if(photoWaterfront){photoWaterfrontStats=buildWaterfrontRail(scene,railingStone,night);instances(bands,waterfrontMaterials.band);}else{instances(rails,metal);instances(walls,railingStone);instances(piers,railingStone);instances(bands,bandMaterial);}
if(elevationPreview||flowerClose)raiseProps(scene.children.filter(o=>!beforeRail.has(o)),(x,z)=>x>shoreline(z)[0]-2?(flowerClose?flowerDeckHeight(z,kartaWall):(connectedElevation?connectedRailHeight(z):railHeight(z))):height(x,z));
const terraceStats=detailedStreet&&!flowerClose?buildTerraces(scene,paving,northDeckSurface,elevationPreview?height:null):null;
const deckStats=detailedStreet&&northDeckSurface&&!elevationPreview?await buildNorthDeck(scene,paving,raisedNorthDeck):null;
let northRailStats=null;if(detailedStreet&&northDeckSurface&&!elevationPreview&&params.get('northRail')!=='off'){const {buildNorthRail}=await import('./northRail.js');northRailStats=await buildNorthRail(scene,night,raisedNorthDeck?northSteps.height-.025:0);}
const flowerStats=flowerClose?await buildFlowerWalk(scene,paving,kartaWall,params.get('kartaRelief')!=='off'):null;
const promenadeGroundStats=realism&&!night&&!elevationPreview&&params.get('groundCapture')==='1'?await buildPromenadeGround(scene):null;
const beforePlanters=new Set(scene.children);
const photoPlanterStats=photoPlanters?await buildPhotoPlanters(scene,night,elevationPreview?(x,z)=>accessPath(x,z,.4)||(connectedElevation&&Math.max(measuredWallWeight(z),ownerNorthWallWeight(z))>.7&&connectedSectionFraction(x,z)>.12&&connectedSectionFraction(x,z)<.82):null):null;
if(elevationPreview)raiseProps(scene.children.filter(o=>!beforePlanters.has(o)));
const connectedWallStats=connectedElevation&&params.get('connectedWallTexture')!=='off'?await buildConnectedWallSurface(scene,night):null;
const roadsidePlanterStats=connectedElevation&&params.get('roadsidePlanters')!=='off'?await buildRoadsidePlanters(scene,height,night):null;
if(detailedStreet&&!elevationPreview)addRailContactShadows(scene,piers.filter(p=>p[1]===.43).map(p=>[p[0],p[2]]));
let facadeMaps=null;
if(!night&&params.get('facades')!=='off'){
 const loader=new THREE.TextureLoader(),[customs,hsbc,hsbcCrown,peace,merchants,telegraph,bank]=await Promise.all(['customs-facade.webp','hsbc-facade.webp','hsbc-crown.webp','peace-facade.webp','merchants-facade.webp','telegraph-facade.webp','bank-of-china-facade.webp'].map(f=>loader.loadAsync(assetUrl('facades/'+f))));
 for(const tex of [customs,hsbc,hsbcCrown,peace,merchants,telegraph,bank]){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const local=await Promise.all(centralRowKeys.map(k=>loader.loadAsync(assetUrl('facades/'+k+'-facade.webp'))));
 for(const tex of local){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const taiwanSouth=await loader.loadAsync(assetUrl('facades/taiwan-south.webp'));taiwanSouth.colorSpace=THREE.SRGBColorSpace;taiwanSouth.anisotropy=8;
 const porticoTextures=await Promise.all(['customs-gate-right','customs-gate-center','customs-gate-left','customs-column-stone','customs-sidewalk'].map(f=>loader.loadAsync(assetUrl('facades/'+f+'.webp'))));
 for(const tex of porticoTextures){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const customsPortico=params.get('customsPortico')==='off'?null:{gates:porticoTextures.slice(0,3),column:porticoTextures[3],paving:porticoTextures[4]};
 facadeMaps={customs,hsbc,hsbcCrown,peace,merchants,telegraph,bank,taiwanSouth,customsPortico,neuralRelief:params.get('neuralRelief')==='1',central:Object.fromEntries(centralRowKeys.map((k,i)=>[k,local[i]]))};
 if(realism&&params.get('promenadeArchitecture')!=='off')facadeMaps.promenadeArchitecture=await loadPromenadeArchitecture();
}else if(night&&params.get('facades')!=='off'){
 const loader=new THREE.TextureLoader(),[telegraphNight,bankNight]=await Promise.all(['telegraph-night.webp','bank-of-china-night.webp'].map(f=>loader.loadAsync(assetUrl('facades/'+f))));
 for(const tex of [telegraphNight,bankNight]){tex.colorSpace=THREE.SRGBColorSpace;tex.anisotropy=8;}
 const centralNightKeys=['daily-news','chartered','yokohama'];const nightFronts=params.get('centralNight')!=='off'?await Promise.all(centralNightKeys.map(k=>loader.loadAsync(assetUrl('facades/'+k+'-night.webp')))):[];for(const t of nightFronts){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 const dailyNewsPavilion=nightFronts.length?await loader.loadAsync(assetUrl('facades/daily-news-pavilion-night.webp')):null;if(dailyNewsPavilion)dailyNewsPavilion.colorSpace=THREE.SRGBColorSpace;
 const iconicNames=['customs-night-body','hsbc-night-body','peace-night-body','peace-night-south','customs-clock-night','customs-clock-shaft-night','peace-night-crown','peace-night-crown-south','hsbc-night-crown'];const iconicTextures=params.get('iconicNight')!=='off'?await Promise.all(iconicNames.map(k=>loader.loadAsync(assetUrl('facades/'+k+'.webp')))):[];for(const t of iconicTextures){t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;}
 facadeMaps={telegraphNight,bankNight,dailyNewsPavilion,iconicNight:Object.fromEntries(iconicTextures.map((t,i)=>[iconicNames[i],t])),centralNight:Object.fromEntries(nightFronts.map((t,i)=>[centralNightKeys[i],t]))};
 // Reviewed 2019 panorama provides consistent observed upper-facade light
 // for three previously untextured night fronts. Occluded lower sections
 // are estimated from the existing daytime maps.
 if(params.get('panoramaNight')!=='off'&&params.get('centralNight')!=='off'){
  const keys=['communications','russo','palace'],maps=await Promise.all(keys.map(k=>loader.loadAsync(assetUrl('facades/'+k+'-panorama-night.webp'))));
  maps.forEach((t,i)=>{t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;facadeMaps.centralNight[keys[i]]=t;});
  facadeMaps.panoramaNightKeys=keys;
 }
}
const southernEnabled=params.get('southernLandmarks')!=='off';facadeMaps=facadeMaps||{};facadeMaps.southernEnabled=southernEnabled;
if(!night&&southernEnabled&&params.get('facades')!=='off'){const {loadSouthernLandmarks}=await import('./southernLandmarks.js');facadeMaps.southern=await loadSouthernLandmarks();}
const northernEnabled=params.get('northernLandmarks')!=='off';facadeMaps.northernEnabled=northernEnabled;
if(northernEnabled&&params.get('facades')!=='off'&&(!night||params.get('northernNight')!=='off')){const {loadNorthernLandmarks}=await import('./northernLandmarks.js');facadeMaps.northern=await loadNorthernLandmarks(night,params.get('centralNight')!=='off');}
if(realism&&!night&&params.get('dayLandmark2022')!=='off'){
 const names=['customs-clock-east-2022','customs-clock-south-2022','customs-shaft-east-2022','customs-shaft-south-2022','hsbc-dome-stone-2022','hsbc-drum-2022'];
 const loader=new THREE.TextureLoader(),textures=await Promise.all(names.map(n=>loader.loadAsync(assetUrl('facades/'+n+'.webp'))));
 textures.forEach(t=>{t.colorSpace=THREE.SRGBColorSpace;t.anisotropy=8;});
 facadeMaps.dayLandmark2022=Object.fromEntries(names.map((n,i)=>[n,textures[i]]));
}
if(realism&&facadeMaps&&params.get('bundCenter')!=='off')facadeMaps.bundCenter=await loadBundCenterTexture();
if(realism&&params.get('signalTower')!=='off')facadeMaps.signalTower=await loadSignalTower();
const priorCityNodes=new Set(scene.children);buildCity(scene,landmarkStone,night,facadeMaps,params.get('contextTiles')==='1',capturedFacade,photoSkyline,julySkyline);const cityNodes=scene.children.filter(o=>!priorCityNodes.has(o));let capturedStats=null,skylineStats=null,videoOverlayStats=null,lionStats=null,capturedBlend=null,ownerProjection=null,ownerLayers=null;
if(ownerSkyline){const {createOwnerSkylineProjection}=await import('./ownerSkylineProjection.js');ownerProjection=await createOwnerSkylineProjection(cityNodes);}
let lionPromise=null;
 function ensureLion(){
  if(params.get('lion')==='off')return Promise.resolve(null);
  if(!lionPromise)lionPromise=import('./videoLion.js').then(m=>m.addMappedLion(scene,night)).then(v=>lionStats=v).catch(e=>{console.warn('Captured lion could not load',e);return null;});
  return lionPromise;
 }
 if(lionClose)await ensureLion();
if(correctedOverlay){const {buildCorrectedStreetGeometry}=await import('./correctedStreetGeometry.js');videoOverlayStats=await buildCorrectedStreetGeometry(scene,params.get('localOverlap')==='1');if(params.get('capturedBlend')==='1'){const {createCapturedViewBlend}=await import('./capturedViewBlend.js');capturedBlend=createCapturedViewBlend(videoOverlayStats,renderer);}}
if(videoOverlay){const {buildVideoWalkGeometry,videoWalkData}=await import('./videoWalkGeometry.js');const v=await buildVideoWalkGeometry(scene,false,true);videoOverlayStats={...v,views:videoWalkData.views};for(const m of v.meshes){m.material.polygonOffset=true;m.material.polygonOffsetFactor=-1;m.material.polygonOffsetUnits=-1;}}
if(ownerLayer){const {buildOwnerSkylineLayers}=await import('./ownerSkylineLayers.js');ownerLayers=await buildOwnerSkylineLayers(scene);skylineStats=ownerLayers.stats();}
if(photoSkyline&&!ownerLayer){const {buildSkylineProxy,buildLayeredSkyline,buildStereoSkyline}=await import('./skylineProxy.js');skylineStats=await (julySkyline?buildStereoSkyline(scene,true):!night&&params.get('skylineWarp')==='1'?buildSkylineProxy(scene):!night&&stereoSkyline&&params.get('skylineStereoRaw')==='1'?buildStereoSkyline(scene):buildLayeredSkyline(scene,night,stereoSkyline&&!night,geographicSkyline));}
if(capturedFacade){const {buildCapturedFacade}=await import('./capturedFacade.js');capturedStats=await buildCapturedFacade(scene,{showPoints:params.get('capturePoints')==='1',raw:params.get('captureRaw')==='1',dense:denseCapture});}
const beforeStreet=new Set(scene.children);
const streetStats=await buildStreet(scene,night,terraceStats,params.get('aerialCanopy')!=='off',!photoWaterfront,connectedElevation?(x,z)=>Math.max(measuredWallWeight(z),ownerNorthWallWeight(z))>.7&&connectedSectionFraction(x,z)>.12&&connectedSectionFraction(x,z)<.82:null);if(elevationPreview)raiseProps(scene.children.filter(o=>!beforeStreet.has(o)));const traffic=await createTraffic(scene,night,params.get('realVessels')!=='off');const visitors=await createVisitors(scene,quality,params.get('crowd')!=='off',!night&&params.get('photoCrowd')!=='off',height);const walkingCrowd=await createWalkingCrowd(scene,renderer,quality,realism&&params.get('crowd')!=='off'&&params.get('walkingCrowd')!=='off',height);const nightLighting=night?addNightLighting(scene,photoWaterfront?waterfrontLampPositions().map(([x,y,z])=>[x,y+height(x,z),z]):null):null;
let photoEnabled=!night&&params.has('photo'),photoProjection=null;
const photoButton=document.querySelector('#photo');
if(night){photoButton.disabled=true;photoButton.textContent='Daytime photo mode unavailable at night';}
const weatherButton=document.querySelector('#weather');weatherButton.textContent=night?'Switch to daytime':'Switch to night';weatherButton.onclick=()=>{const next=new URLSearchParams(location.search);if(night){if(realism&&next.get('skylineJuly')==='1')next.set('weather','sunny');else next.delete('weather');}else{next.set('weather','night');next.delete('photo')}location.search=next.toString();};
const daylightButton=document.querySelector('#daylight');
daylightButton.disabled=night;daylightButton.textContent=sunny?'Overcast daylight':'Sunny daylight';
const julyButton=document.querySelector('#skyline-july');julyButton.textContent=julySkyline?'April photographic skyline':'July sunny stereo skyline';julyButton.onclick=()=>{const next=new URLSearchParams(location.search);if(julySkyline){next.delete('skylineJuly');next.delete('weather');}else{next.set('skylineCapture','1');next.set('skylineJuly','1');next.set('weather','sunny');next.delete('skylineStereo');next.delete('skylineStereoRaw');next.delete('skylineWarp');next.delete('capturedFacade');next.delete('photo');}location.search=next.toString();};
const stereoButton=document.querySelector('#skyline-stereo');stereoButton.textContent=stereoSkyline?'Exit stereo skyline study':'Stereo skyline study';stereoButton.onclick=()=>{const next=new URLSearchParams(location.search);if(stereoSkyline){next.set('skylineStereo','0');next.delete('skylineStereoRaw');}else{next.set('skylineCapture','1');next.set('skylineStereo','1');next.delete('skylineJuly');next.delete('weather');next.delete('skylineWarp');next.delete('photo');next.delete('capturedFacade');}location.search=next.toString();};
document.querySelector('#owner-layer').onclick=()=>{location.search=ownerLayer?'?realism=1&skylineCapture=1':'?realism=1&ownerLayer=1&elevation=connected&plaza=1&weather=sunny'};
document.querySelector('#owner-skyline').onclick=()=>{location.search=ownerSkyline?'?realism=1&skylineCapture=1':'?realism=1&ownerSkyline=1&elevation=connected&plaza=1&weather=sunny'};
const skylineButton=document.querySelector('#skyline-capture');skylineButton.textContent=photoSkyline?'Original modeled skyline':'Photographic skyline study';skylineButton.onclick=()=>{const next=new URLSearchParams(location.search);if(photoSkyline){next.set('skylineCapture','0');next.delete('skylineJuly');next.delete('skylineStereo');next.delete('skylineStereoRaw');}else{next.set('skylineCapture','1');next.delete('photo');next.delete('capturedFacade');}location.search=next.toString();};
const neuralReliefButton=document.querySelector('#neural-relief');neuralReliefButton.textContent=params.get('neuralRelief')==='1'?'Original facade relief':'Neural facade relief';neuralReliefButton.onclick=()=>{const next=new URLSearchParams(location.search);if(params.get('neuralRelief')==='1')next.delete('neuralRelief');else{next.set('neuralRelief','1');next.set('plaza','1');next.delete('weather');}location.search=next.toString();};
document.querySelector('#neural-row').onclick=()=>{location.search='?neuralStudy=1'};
document.querySelector('#mapillary-gaussian').onclick=()=>{location.search='?mapillaryGaussian=1'+(capture?'&capture=1':'')};
document.querySelector('#mapillary-gaussian360').onclick=()=>{location.search='?mapillaryPilot=1&gaussian360=1'+(capture?'&capture=1':'')};
document.querySelector('#mapillary-route').onclick=()=>{location.search='?mapillaryRoute=1&fullRoute=1'+(capture?'&capture=1':'')};
document.querySelector('#mapillary-pilot').onclick=()=>{location.search='?mapillaryPilot=1'+(capture?'&capture=1':'')};
document.querySelector('#mapillary-corridor').onclick=()=>{location.search='?mapillaryCorridor=1&groundStable=1'+(capture?'&capture=1':'')};
document.querySelector('#mapillary-study').onclick=()=>{location.search='?mapillaryStudy=1'};
document.querySelector('#panorama-study').onclick=()=>{location.search='?panoramaStudy=1&panoLayered=1'+(capture?'&capture=1':'')};
document.querySelector('#track-study').onclick=()=>{location.search='?trackStudy=1'};
document.querySelector('#corrected-track').onclick=()=>{location.search='?trackStudy=1&correctedTrack=1'};
const lb=document.querySelector('#local-blend-study');lb.textContent=capturedBlend?'Blending: on':'Multi-view photographic blend';lb.onclick=()=>{if(!capturedBlend){location.search='?correctedOverlay=1&localOverlap=1&capturedBlend=1';return;}const enabled=!capturedBlend.stats().enabled;capturedBlend.setEnabled(enabled);lb.textContent='Blending: '+(enabled?'on':'off');};document.querySelector('#corrected-overlay').textContent=correctedOverlay?'Return to waterfront':'Corrected photographic street overlay';
document.querySelector('#corrected-overlay').onclick=()=>{location.search=correctedOverlay?'':'?correctedOverlay=1'};
const geoButton=document.querySelector('#geo-skyline');geoButton.textContent=geographicSkyline?'Use original skyline appearance':'Geographically anchored skyline';geoButton.onclick=()=>{const q=new URLSearchParams(location.search);if(geographicSkyline)q.delete('geoSkyline');else{q.set('geoSkyline','1');q.set('realism','1');q.set('skylineCapture','1');q.delete('skylineJuly');q.delete('skylineWarp');q.delete('skylineStereoRaw');}location.search=q.toString();};
document.querySelector('#connected-elevation').textContent=connectedElevation?'Return to original terrain':'Connected raised waterfront';document.querySelector('#connected-elevation').onclick=()=>{location.search=connectedElevation?'?realism=1':'?realism=1&elevation=connected&plaza=1';};
document.querySelector('#elevation-study').textContent=elevationPreview?'Return to flat waterfront':'Waterfront elevation study';document.querySelector('#elevation-study').onclick=()=>{location.search=elevationPreview?'?realism=1':'?realism=1&elevation=1&plaza=1';};
document.querySelector('#north-deck').textContent=northDeckClose?'Return to waterfront':'North plaza deck';document.querySelector('#north-deck').onclick=()=>{location.search=northDeckClose?'':'?northDeck=1'};
document.querySelector('#realism-preview').textContent=realism?'Exit best realism preview':'Best realism preview';document.querySelector('#realism-preview').onclick=()=>{location.search=realism?'':'?realism=1&skylineCapture=1&skylineStereo=1';};
document.querySelector('#southern-row').onclick=()=>{if(northDeckClose||correctedOverlay||flowerClose||customsClose||lionClose){location.search='?southView=1';return;}setSouthernView();};
document.querySelector('#extended-dense').onclick=()=>{location.search='?videoWalkStudy=1&extendedDense=1'};
document.querySelector('#aerial-study').onclick=()=>{location.search='?aerialStudy=1'};
const flowerButton=document.querySelector('#flower-walk');flowerButton.textContent=flowerClose?'Return to upper waterfront':(window.__bundCompact?'Measured lower promenade':'Lower promenade flower wall');flowerButton.onclick=()=>{location.search=flowerClose?'':('?flowerClose=1'+(capture?'&capture=1&quality=low&crowd=off':''))};
 document.querySelector('#lion-study').onclick=()=>{location.search='?lionStudy=1'};
 document.querySelector('#video-walk').onclick=()=>{location.search='?videoWalkStudy=1&videoCombined=1'};
const videoContextButton=document.querySelector('#video-context');videoContextButton.textContent=videoOverlay?'Disable captured video surfaces':'Experimental video geometry in mapped street';videoContextButton.onclick=()=>{const q=new URLSearchParams(location.search);if(videoOverlay)q.delete('videoWalkOverlay');else{q.delete('lionClose');q.set('customsClose','1');q.set('videoWalkOverlay','1');q.delete('weather');q.delete('photo');}location.search=q.toString();};
const customsButton=document.querySelector('#customs-close');customsButton.textContent=customsClose?'Return to waterfront':'Customs House close-up';customsButton.onclick=()=>{const next=new URLSearchParams(location.search);if(customsClose){next.delete('customsClose');next.delete('videoWalkOverlay');}else{next.delete('lionClose');next.set('customsClose','1');next.delete('weather');next.delete('photo');next.delete('capturedFacade');}location.search=next.toString();};
const plazaButton=document.querySelector('#plaza');plazaButton.textContent=plaza?'River-edge corridor':'Explore plaza and sidewalk';plazaButton.onclick=()=>{const next=new URLSearchParams(location.search);if(plaza)next.delete('plaza');else next.set('plaza','1');location.search=next.toString();};
document.querySelector('#dense-capture').onclick=()=>{location.search='?weather=night&capturedFacade=1&captureDense=1&captureView=1&plaza=1'};
const capturedButton=document.querySelector('#captured-facade');capturedButton.textContent=capturedFacade?'Original night facade':'Captured night facade';capturedButton.onclick=()=>{const next=new URLSearchParams(location.search);if(capturedFacade){next.delete('capturedFacade');next.delete('capturePoints');next.delete('captureRaw');next.delete('captureDense');next.delete('captureView')}else{next.set('weather','night');next.set('capturedFacade','1');next.set('captureView','1');next.delete('photo')}location.search=next.toString();};
daylightButton.onclick=()=>{const next=new URLSearchParams(location.search);if(sunny){next.delete('weather');next.delete('skylineJuly');}else{next.set('weather','sunny');if(realism&&photoSkyline){next.set('skylineCapture','1');next.set('skylineJuly','1');}}location.search=next.toString();};
async function loadPhotos(){if(!photoProjection){const {createPhotoProjection}=await import('./photoProjection.js');photoProjection=await createPhotoProjection(cityNodes,renderer,{occlusion:params.get('photoOcclusion')!=='off'});}return photoProjection;}
if(photoEnabled){await loadPhotos();photoButton.textContent='Photo detail: on';}
photoButton.onclick=async()=>{if(!photoEnabled){photoButton.disabled=true;photoButton.textContent='Loading photos…';try{await loadPhotos();photoEnabled=true;}catch(e){console.error(e);}finally{photoButton.disabled=false;}}else photoEnabled=false;photoButton.textContent=photoEnabled?'Photo detail: on':'Photo detail: off';};
if(correctedOverlay){photoButton.textContent=correctedOverlayVisible?'Captured surfaces: on':'Captured surfaces: off';photoButton.onclick=()=>{correctedOverlayVisible=!correctedOverlayVisible;photoButton.textContent=correctedOverlayVisible?'Captured surfaces: on':'Captured surfaces: off';};}
const n=128,arr=makeWaveNormalData(n);const normals=new THREE.DataTexture(arr,n,n);normals.wrapS=normals.wrapT=THREE.RepeatWrapping;normals.needsUpdate=true;
const river=new Water(new THREE.PlaneGeometry(3000,1500),{textureWidth:low?128:quality==='high'?512:256,textureHeight:low?128:quality==='high'?512:256,waterNormals:normals,sunDirection:sun,sunColor:night?0x112037:0xffeee0,waterColor:night?0x0e202e:0x5f7069,distortionScale:night?2.4:3.2,fog:true});river.rotation.x=-Math.PI/2;river.position.set(400,-.95,0);scene.add(river);
// Shallow, turbid river: cap mirror contribution and retain diffuse sediment color at grazing angles.
river.material.fragmentShader=river.material.fragmentShader.replace('vec3 scatter = theta * waterColor;','vec3 scatter = waterColor * (0.72 + 0.28 * theta);').replace('reflectionSample + specularLight * shadowMask, reflectance',night?'reflectionSample * vec3(1.09, 1.05, 1.1) + specularLight * shadowMask, reflectance * 0.85':'reflectionSample * vec3(0.73, 0.79, 0.77) + specularLight * shadowMask, reflectance * 0.30');
river.material.uniforms.size.value=8;river.material.needsUpdate=true;
// The river reflectance is reused for at most three frames when the view is still.
const mirrorRender=river.onBeforeRender;
let mirrorFrames=Infinity,mirrorPosition=new THREE.Vector3(),mirrorOrientation=new THREE.Quaternion();
river.onBeforeRender=function(...args){
 const view=args[2];
 if(reflectionDue({framesSince:mirrorFrames,positionDelta:view.position.distanceTo(mirrorPosition),angularDelta:view.quaternion.angleTo(mirrorOrientation),quality})){
  mirrorRender.apply(this,args);mirrorPosition.copy(view.position);mirrorOrientation.copy(view.quaternion);mirrorFrames=0;
 }else mirrorFrames++;
};
const wetNight=night&&!elevationPreview&&params.get('wet')==='1';let wetPaving=null;
if(wetNight){const {createWetPavement}=await import('./wetPavement.js');wetPaving=createWetPavement(scene,river,camera,quality);}
const wetButton=document.querySelector('#wet-paving');wetButton.disabled=!night||elevationPreview;wetButton.textContent=wetNight?'Dry pavement':'Wet night pavement';wetButton.onclick=()=>{const q=new URLSearchParams(location.search);if(wetNight)q.delete('wet');else q.set('wet','1');location.search=q.toString();};

const shadowOrigin=new THREE.Vector3(1e6,0,1e6);
let shadowTime=-1;
function updateShadows(time){
 if(low)return;
 if(shadowOrigin.distanceTo(camera.position)>2||time-shadowTime>.22){
  shadowOrigin.copy(camera.position);shadowTime=time;
  light.target.position.set(camera.position.x,0,camera.position.z);
  light.position.copy(light.target.position).addScaledVector(sun,130);
  renderer.shadowMap.needsUpdate=true;
 }
}
let composer=null;
let aoEnabled=false;
if(realism&&!night&&!low&&params.get('ao')!=='off'){
 const [{EffectComposer},{RenderPass},{OutputPass},{ContactAOPass}]=await Promise.all([import('three/addons/postprocessing/EffectComposer.js'),import('three/addons/postprocessing/RenderPass.js'),import('three/addons/postprocessing/OutputPass.js'),import('./contactAO.js')]);
 const size=renderer.getDrawingBufferSize(new THREE.Vector2()),target=new THREE.WebGLRenderTarget(size.x,size.y,{type:THREE.HalfFloatType,depthBuffer:true,stencilBuffer:false});
 target.depthTexture=new THREE.DepthTexture(size.x,size.y,THREE.UnsignedIntType);target.depthTexture.minFilter=target.depthTexture.magFilter=THREE.NearestFilter;
 composer=new EffectComposer(renderer,target);composer.setPixelRatio(renderer.getPixelRatio());composer.setSize(innerWidth,innerHeight);composer.addPass(new RenderPass(scene,camera));composer.addPass(new ContactAOPass(camera));composer.addPass(new OutputPass());aoEnabled=true;
}
if(night&&!low){
 const [{EffectComposer},{RenderPass},{UnrealBloomPass},{OutputPass}]=await Promise.all([import('three/addons/postprocessing/EffectComposer.js'),import('three/addons/postprocessing/RenderPass.js'),import('three/addons/postprocessing/UnrealBloomPass.js'),import('three/addons/postprocessing/OutputPass.js')]);
 composer=new EffectComposer(renderer);
 composer.addPass(new RenderPass(scene,camera));
 composer.addPass(new UnrealBloomPass(new THREE.Vector2(innerWidth,innerHeight),.52,.42,.9));
 composer.addPass(new OutputPass());
}
const keys=new Set();const canvas=renderer.domElement;
addEventListener('keydown',e=>{if(['KeyW','KeyA','KeyS','KeyD','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','ShiftLeft'].includes(e.code)){e.preventDefault();keys.add(e.code)}});
addEventListener('keyup',e=>keys.delete(e.code));addEventListener('blur',()=>keys.clear());
document.querySelector('#start').onclick=()=>{try{const lock=canvas.requestPointerLock();lock?.catch(()=>{document.querySelector('#start').textContent='Mouse lock unavailable; use view buttons';});}catch{document.querySelector('#start').textContent='Mouse lock unavailable; use view buttons';}};
document.addEventListener('pointerlockchange',()=>{document.querySelector('#guide').style.visibility=document.pointerLockElement?'hidden':'visible';document.body.classList.toggle('immersive',document.pointerLockElement===canvas);keys.clear()});
document.addEventListener('mousemove',e=>{if(document.pointerLockElement===canvas){camera.rotation.y-=e.movementX*.002;camera.rotation.x=THREE.MathUtils.clamp(camera.rotation.x-e.movementY*.002,-1.15,1.15)}});
document.querySelector('#east').onclick=()=>{camera.rotation.y=-Math.PI/2;camera.rotation.x=.19;};
function scenicPoint(name){if(northDeckClose){const z=name==='north'?-310:-200,ls=northDeckIntervals(z,raisedNorthDeck),l=ls.find(r=>r[1]-r[0]>2)||ls[0];camera.position.set((l[0]+l[1])/2,1.68+northDeckElevation((l[0]+l[1])/2,z,raisedNorthDeck),z);camera.rotation.y=name==='north'?Math.PI:0;camera.rotation.x=0;return;}if(correctedOverlay){const sorted=[...videoOverlayStats.views].sort((a,b)=>a.camera[2]-b.camera[2]),v=name==='north'?sorted[0]:sorted[sorted.length-1];camera.position.fromArray(v.camera);camera.up.fromArray(v.up);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...v.forward)));camera.fov=v.verticalFov;camera.updateProjectionMatrix();return;}if(flowerClose){const z=name==='north'?140:229,l=flowerLimits(z,kartaWall);camera.position.set((l.minX+l.maxX)/2,1.68,z);camera.rotation.y=name==='north'?Math.PI:0;camera.rotation.x=0;return;}if(customsClose||lionClose){const q=new URLSearchParams(location.search);q.delete('lionClose');q.delete('customsClose');q.delete('videoWalkOverlay');location.search=q.toString();return;}let z=name==='north'?-185:190;camera.position.set(shoreline(z)[0]-9,1.68+height(shoreline(z)[0]-9,z),z);const v=referenceViews[name==='north'?'pudong':'bund'];camera.rotation.set(v.pitch,v.yaw,0,'YXZ');camera.fov=name==='north'?48:55;camera.updateProjectionMatrix();}
document.querySelector('#north').onclick=()=>scenicPoint('north');
document.querySelector('#south').onclick=()=>scenicPoint('south');
document.querySelector('#west').onclick=()=>{const b=map.west.find(b=>b.id==='178407318'),[x,z]=center(b);camera.rotation.y=Math.atan2(camera.position.x-x,camera.position.z-z);camera.rotation.x=.23;};
camera.rotation.x=.19;
if(capturedFacade&&params.get('captureView')==='1'&&!reference){const z=275;const nearX=19.8;camera.position.set(denseCapture&&plaza&&plazaContains(nearX,z)?nearX:shoreline(z)[0]-9,1.68,z);camera.rotation.y=Math.atan2(camera.position.x+5,camera.position.z-288);camera.rotation.x=.11;camera.fov=55;camera.updateProjectionMatrix();}
if(lionClose&&!reference&&lionStats){const a=southLion?lionStats.southLocation:lionStats.location;camera.position.set(a.x+4.4,1.68,a.z-1.7);camera.lookAt(a.clone().add(new THREE.Vector3(0,.56,0)));camera.fov=58;camera.updateProjectionMatrix();}
function setSouthernView(){const z=282;camera.position.set(shoreline(z)[0]-7,1.68+height(shoreline(z)[0]-7,z),z);camera.lookAt(new THREE.Vector3(13,11,340));camera.fov=62;camera.updateProjectionMatrix();}
if(params.get('southView')==='1'&&!reference)setSouthernView();
if(northDeckClose&&!reference){const fromPhoto=params.get('panoReturn')==='1',z=fromPhoto?-220:-278,targetX=fromPhoto?-11:6,l=northDeckIntervals(z,raisedNorthDeck).find(r=>r[0]<=targetX&&r[1]>=targetX)||northDeckIntervals(z,raisedNorthDeck)[0];const x=Math.max(l[0]+.4,Math.min(targetX,l[1]-.4));camera.position.set(x,1.68+northDeckElevation(x,z,raisedNorthDeck),z);camera.rotation.y=fromPhoto?-Math.PI/2:Math.PI;camera.rotation.x=-.03;camera.fov=66;camera.updateProjectionMatrix();}
if(correctedOverlay&&!reference){const v=videoOverlayStats.views.find(q=>q.frame==='C61')||videoOverlayStats.views[0];camera.position.fromArray(v.camera);camera.up.fromArray(v.up);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...v.forward)));camera.fov=v.verticalFov;camera.updateProjectionMatrix();}
if(flowerClose&&!reference){const z=207,l=flowerLimits(z,kartaWall);camera.position.set((l.minX+l.maxX)/2,1.68,z);camera.rotation.y=0;camera.rotation.x=.035;camera.fov=65;camera.updateProjectionMatrix();}
if(customsClose&&!reference){if(videoOverlay){const v=videoOverlayStats.views[0];camera.position.fromArray(v.camera);camera.up.fromArray(v.up);camera.lookAt(camera.position.clone().add(new THREE.Vector3(...v.forward)));camera.fov=v.verticalFov;}else{camera.position.set(-45,1.68,119);camera.rotation.set(.19,Math.PI/2,0,'YXZ');camera.fov=70;}camera.updateProjectionMatrix();}
if(elevationPreview&&!reference&&!params.get('southView')){camera.position.set(shoreline(-148)[0]-9,1.68,-148);}
if(elevationPreview&&!reference)camera.position.y=1.68+height(camera.position.x,camera.position.z);
if(reference){applyReference(camera,reference);document.body.classList.add('reference');}
let prev=performance.now(),frames=0,elapsed=0,simulationTime=0,scaleElapsed=0,scaleFrames=0;
const status=document.querySelector('#status');
function frame(now){
 const realDt=Math.max(0,(now-prev)/1000),dt=Math.min(realDt,.25);prev=now;
 const f=Number(keys.has('KeyW')||keys.has('ArrowUp'))-Number(keys.has('KeyS')||keys.has('ArrowDown'));
 const s=Number(keys.has('KeyD')||keys.has('ArrowRight'))-Number(keys.has('KeyA')||keys.has('ArrowLeft'));
 // Preserve walk speed at lower FPS by substepping the navigation integrator.
 if(!reference&&!(capture&&params.get('freeCapture')==='1'))for(let remain=dt;remain>1e-6;remain-=.05){
  const p=(northDeckClose?((p,y,f,s,dt,r)=>walkNorthDeck(p,y,f,s,dt,r,raisedNorthDeck)):correctedOverlay?walkCaptured:flowerClose?((p,y,f,s,dt,r)=>walkFlower(p,y,f,s,dt,r,kartaWall)):lionClose?walkLion:customsClose?walkCustoms:plaza?((p,y,f,s,dt,r)=>(elevationPreview?walkElevationPlaza:walkPlaza)(p,y,f,s,dt,r,photoPlanters,connectedElevation)):walk)(camera.position,camera.rotation.y,f,s,Math.min(remain,.05),keys.has('ShiftLeft'),lionClose?southLion:videoOverlay);
  camera.position.x=p.x;camera.position.z=p.z;if(correctedOverlay)camera.position.y=p.y;else if(northDeckClose)camera.position.y=1.68+northDeckElevation(p.x,p.z,raisedNorthDeck);else if(elevationPreview)camera.position.y=1.68+height(p.x,p.z);
 }
 if(!lionPromise&&params.get('lion')!=='off'&&Math.hypot(camera.position.x+40,camera.position.z-180)<100)ensureLion();
 if(videoOverlayStats){
  // The nearest reconstructed capture is selected instead of layering
  // all potentially inconsistent surfaces over one another.
  let nearest=0,best=Infinity;videoOverlayStats.views.forEach((v,i)=>{const d=Math.hypot(camera.position.x-v.camera[0],camera.position.z-v.camera[2]);if(d<best){best=d;nearest=i;}});
  videoOverlayStats.meshes.forEach((m,i)=>m.visible=i===nearest&&(!correctedOverlay||correctedOverlayVisible));capturedBlend?.update(camera,nearest);
 }
 skylineStats?.update?.(camera);visitors.update?.(camera);walkingCrowd.update(camera,dt);simulationTime+=dt;river.material.uniforms.time.value=simulationTime;traffic.update(simulationTime);
 photoProjection?.update(camera,photoEnabled,referenceName);ownerProjection?.update(camera);ownerLayers?.update(camera);
 nightLighting?.update(camera);updateShadows(simulationTime);if(composer)composer.render();else renderer.render(scene,camera);
 frames++;elapsed+=realDt;scaleElapsed+=realDt;scaleFrames++;
 if(elapsed>.6||capture){
  const mode=ownerLayer?'owner photograph-conditioned skyline':ownerSkyline?'owner depth-tested skyline projection':elevationPreview?(connectedElevation?'connected waterfront terrain study':'waterfront elevation study'):northDeckClose?'north plaza deck':correctedOverlay?'corrected captured street overlay':flowerClose?'lower promenade flower wall':lionClose?'HSBC lion close-up':videoOverlay?'Video stereo with mapped context':customsClose?'Customs House local sidewalk':julySkyline?'July photographic stereo surface':photoSkyline?'photographic skyline proxy':capturedFacade?(denseCapture?'dense facade study':'experimental captured facade'):night?'night study':photoEnabled?'photo-assisted':'mapped massing';
  status.textContent=capture?`Walkable ${northDeckClose?122:correctedOverlay?Math.round(capturedPathStats.length):flowerClose?100:lionClose?18:customsClose?(videoOverlay?37:22):bounds.maxZ-bounds.minZ} m · capture mode · ${mode}`:`Walkable ${northDeckClose?122:correctedOverlay?Math.round(capturedPathStats.length):flowerClose?100:lionClose?18:customsClose?(videoOverlay?37:22):bounds.maxZ-bounds.minZ} m · ${Math.round(frames/elapsed)} FPS · ${Math.round(renderScale*100)}% render scale · ${mode}`;
  frames=0;elapsed=0;
 }
 if(!capture&&quality==='auto'&&scaleElapsed>2.0){
  const newScale=adaptiveScale(renderScale,maximumScale,scaleFrames/scaleElapsed);
  if(Math.abs(newScale-renderScale)>.015){renderScale=newScale;renderer.setPixelRatio(renderScale);renderer.setSize(innerWidth,innerHeight);composer?.setPixelRatio(renderScale);composer?.setSize(innerWidth,innerHeight);}
  scaleElapsed=0;scaleFrames=0;
 }
 if(!capture)requestAnimationFrame(frame);
}

addEventListener('resize',()=>{camera.aspect=innerWidth/innerHeight;camera.updateProjectionMatrix();renderer.setSize(innerWidth,innerHeight);composer?.setSize(innerWidth,innerHeight)});
window.__bund={camera,renderer,ownerSkylineStats:()=>ownerProjection?.stats(),ownerLayerStats:()=>ownerLayers?.stats(),ownerLayerRaw:v=>ownerLayers?.raw(v),ownerLayerFill:v=>ownerLayers?.fill(v),ownerSkylineDebug:v=>ownerProjection?.debug(v),elevationStats:()=>elevationStats,roadsidePlanterStats:()=>roadsidePlanterStats,connectedWallStats:()=>connectedWallStats,elevationAt:height,capturedBlend:()=>capturedBlend,boatStats:()=>traffic.stats(),waterfrontStats:()=>photoWaterfrontStats,promenadeGroundStats:()=>promenadeGroundStats,photoClouds:()=>realism&&overcast&&params.get('photoClouds')!=='off',photoPlanterStats:()=>photoPlanterStats,promenadeArchitectureStats:()=>facadeMaps?.promenadeArchitecture?promenadeArchitectureStats:null,dayLandmarkStats:()=>facadeMaps?.dayLandmark2022?{maps:Object.keys(facadeMaps.dayLandmark2022).length,hsbcFinialM:54.86}:null,signalTowerStats:()=>facadeMaps?.signalTower?{height:49.8,bodyHeight:36.8}:null,bundCenterStats:()=>facadeMaps?.bundCenter?{height:198.9,petals:16}:null,northRailStats:()=>northRailStats,wetStats:()=>wetPaving?.stats()??null,iconicNightStats:()=>({count:Object.keys(facadeMaps?.iconicNight??{}).length}),centralNightStats:()=>({count:Object.keys(facadeMaps?.centralNight??{}).length,panorama:facadeMaps?.panoramaNightKeys??[]}),northernStats:()=>({enabled:northernEnabled,textured:!!facadeMaps?.northern,buildings:northernEnabled?2:0}),deckStats:()=>deckStats,realismStats:()=>({enabled:realism,ao:aoEnabled,shadows:renderer.shadowMap.enabled,photoSkyline,stereoSkyline}),southernStats:()=>({enabled:southernEnabled,textured:!!facadeMaps?.southern,buildings:southernEnabled?3:0,reliefCells:facadeMaps?.southern?.reliefData?.measuredCells??0}),setCorrectedOverlay:b=>{correctedOverlayVisible=!!b;},flowerStats:()=>flowerStats,streetStats:()=>streetStats,step:()=>frame(prev+50),photoEnabled:()=>photoEnabled,quality:()=>quality,renderScale:()=>renderScale,visitorCount:()=>visitors.count,walkingCrowdStats:()=>walkingCrowd.stats(),photoVisitorCount:()=>visitors.photoCount??0,capturedStats:()=>capturedStats,skylineStats:()=>skylineStats,lionStats:()=>lionStats?{location:lionStats.location.toArray(),triangles:lionStats.triangles,southTriangles:lionStats.southTriangles,southLocation:lionStats.southLocation.toArray(),observed:lionStats.observed}:null,videoOverlayStats:()=>videoOverlayStats?{triangles:videoOverlayStats.triangles,views:videoOverlayStats.views,newTriangles:videoOverlayStats.newTriangles}:null,neuralRelief:()=>!!facadeMaps?.neuralRelief,terraceStats:()=>terraceStats?{count:terraceStats.count,steps:terraceStats.steps,trees:terraceStats.trees.length}:null};requestAnimationFrame(frame);

}
