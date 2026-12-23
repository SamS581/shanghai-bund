import assert from 'node:assert/strict';
import {northDeckElevation,northDeckContains,northDeckIntervals,walkNorthDeck,northSteps} from '../src/northDeck.js';
const z=-280;let p={x:22,z},prior=northDeckElevation(p.x,p.z),heights=new Set([prior]);
for(let i=0;i<115;i++){p=walkNorthDeck(p,Math.PI/2,1,0,.05,false,true);let h=northDeckElevation(p.x,p.z);assert(northDeckContains(p.x,p.z,true));assert(Math.abs(h-prior)<=.16);heights.add(Number(h.toFixed(3)));prior=h;}
assert.equal(prior,northSteps.height);assert.equal(heights.size,8);
for(let i=0;i<115;i++){p=walkNorthDeck(p,-Math.PI/2,1,0,.05,false,true);let h=northDeckElevation(p.x,p.z);assert(Math.abs(h-prior)<=.16);assert(northDeckContains(p.x,p.z,true));prior=h;}
assert.equal(prior,0);
for(const z of northSteps.dividers){const a=northDeckIntervals(z,true);assert(a.length>0);let p={x:28,z};const history=[];for(let i=0;i<180;i++){const q=walkNorthDeck(p,Math.PI/2,1,0,.05,false,true);history.push(northDeckElevation(q.x,q.z));p=q;}assert(!history.some(x=>x===northSteps.height),'Crossed a stair-divider block');}
console.log('Seven distinct rises, descent, and eight stair-divider collision checks passed.');
