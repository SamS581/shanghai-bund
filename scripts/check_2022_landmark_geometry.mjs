import assert from 'node:assert/strict';
import * as THREE from 'three';
import {addLandmark} from '../src/landmarks.js';
import map from '../data/bund-osm.json' with {type:'json'};
const maps=Object.fromEntries(['customs-clock-east-2022','customs-clock-south-2022','customs-shaft-east-2022','customs-shaft-south-2022','hsbc-dome-stone-2022','hsbc-drum-2022'].map(n=>[n,new THREE.Texture()]));
const scene=new THREE.Scene(),stone=new THREE.MeshStandardMaterial(),facadeMaps={customs:new THREE.Texture(),hsbc:new THREE.Texture(),dayLandmark2022:maps};
const hsbc=addLandmark(scene,map.west.find(r=>r.id==='178407325'),stone,false,facadeMaps);
const customs=addLandmark(scene,map.west.find(r=>r.id==='178407318'),stone,false,facadeMaps);
const extent=new THREE.Box3().setFromObject(hsbc);assert(Math.abs(extent.max.y-54.86)<.02);
let dial=0;customs.traverse(o=>{if(o.isMesh&&o.geometry.type==='CircleGeometry'&&Math.abs(o.geometry.parameters.radius-2.7)<1e-5)dial++;});assert.equal(dial,4);
for(const [group,width] of [[customs,19],[hsbc,23]]){const proxy=group.children.find(o=>o.isMesh&&o.geometry.type==='BoxGeometry'&&o.scale.x===width&&o.position.x<0);assert(proxy&&proxy.position.x+proxy.scale.x/2<.2);}
console.log('54.86 m HSBC finial, four actual-size 5.4 m clock dials, and recessed front proxy checks passed.');
