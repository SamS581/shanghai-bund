import assert from 'node:assert/strict';
import {bounds,walk} from '../src/navigation.js';
import {northDeckContains,walkNorthDeck} from '../src/northDeck.js';
import {walkLimits} from '../src/geography.js';
import rail from '../data/north-rail-layout.json' with {type:'json'};
import overlap from '../data/reconstruction/local-overlap-dense.json' with {type:'json'};
assert.equal(bounds.maxZ-bounds.minZ,490);
let p={x:0,z:0};const l=walkLimits(0);p.x=(l.minX+l.maxX)/2;
for(let i=0;i<1500;i++){p=walk(p,i*.013,1,1,.05,true);const l=walkLimits(p.z);assert(p.z>=bounds.minZ&&p.z<=bounds.maxZ);assert(p.x>=l.minX-1e-6&&p.x<=l.maxX+1e-6);}
let q={x:6,z:-278};for(let i=0;i<1400;i++){q=walkNorthDeck(q,i*.01,1,1,.05,true);assert(northDeckContains(q.x,q.z));}
for(const [x,z] of rail.smoothedRail)assert(!northDeckContains(x,z),'Rail center intersects optional walking zone');
assert.equal(overlap.views.length,6);assert.equal(rail.blocks.length,2);assert(rail.smoothedRail.at(-1)[1]-rail.smoothedRail[0][1]>34);
console.log('490 m bounds, 1,500 main-route steps, 1,400 north-deck steps, clear railing and six local capture records passed.');
