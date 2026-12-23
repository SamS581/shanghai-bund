import assert from 'node:assert/strict';
import {planterBounds,planterLayout} from '../src/planterLayout.js';
import {promenade,walkLimits} from '../src/geography.js';
let n=0;
for(let z=planterLayout.first;z<=planterLayout.last;z+=.1){
 const b=planterBounds(z);if(!b)continue;
 assert(b[0]>=promenade(z).roadEast+1-1e-9);
 assert(b[1]<=walkLimits(z).minX-.9+1e-9);
 n++;
}
assert(n>2000);console.log(n,'planter sections safely outside road and main walking path');
import {walkPlaza} from '../src/navigation.js';
import {plazaContains} from '../src/geography.js';
let stopped=0;
for(let z=planterLayout.first+1;z<planterLayout.last;z+=4){
 const b=planterBounds(z,.55);if(!b||!plazaContains(b[1]+1,z)||!plazaContains(b[1]-.1,z))continue;
 let p={x:b[1]+1,z};
 for(let i=0;i<20;i++)p=walkPlaza(p,0,0,-1,.05,false,true);
 assert(p.x>b[1]);stopped++;
}
assert(stopped>10);console.log(stopped,'plaza approaches stopped at modeled planter boundary');
