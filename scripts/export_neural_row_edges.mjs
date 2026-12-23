import {map} from '../src/geography.js';
const ids=['1196704496','1196704497','1196704498','177998982'],out={};
for(const b of map.west.filter(b=>ids.includes(b.id))){
 let e;
 for(let i=0;i<b.ring.length;i++){let a=b.ring[i],c=b.ring[(i+1)%b.ring.length];if(a[1]>c[1])[a,c]=[c,a];const x=(a[0]+c[0])/2,z=(a[1]+c[1])/2,dx=c[0]-a[0],dz=c[1]-a[1],len=Math.hypot(dx,dz);if(len<8||dz/len<.8)continue;const score=x+Math.min(30,len)*.25;if(!e||score>e.score)e={x,z,len,score,dx:dx/len,dz:dz/len}}
 if(e){const pr=b.ring.map(([x,z])=>[x-e.x,z-e.z]).filter(([x,z])=>Math.abs(x*e.dz-z*e.dx)<.85).map(([x,z])=>x*e.dx+z*e.dz);const lo=Math.min(...pr),hi=Math.max(...pr);out[b.id]={north:[e.x+lo*e.dx,e.z+lo*e.dz],south:[e.x+hi*e.dx,e.z+hi*e.dz],width:hi-lo}}
}
console.log(JSON.stringify(out));
