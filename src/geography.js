import data from '../data/bund-osm.json' with {type:'json'};
import promenadeData from '../data/promenade-osm.json' with {type:'json'};
export {promenadeData};
export const map=data;
export function shoreline(z){
  const rows=map.shoreline;
  const i=Math.max(0,Math.min(rows.length-2,Math.floor((z-rows[0][0])/6)));
  const [a,w,e]=rows[i], [b,w2,e2]=rows[i+1], t=Math.max(0,Math.min(1,(z-a)/(b-a)));
  return [w+(w2-w)*t,e+(e2-e)*t];
}
export function promenade(z){
 const rows=promenadeData.rows,w=shoreline(z)[0];
 if(z<rows[0][0]||z>rows.at(-1)[0])return {west:w-19,east:w,walkWest:w-18,walkEast:w,roadWest:w-38,roadEast:w-20,roadWestCenter:w-33,roadEastCenter:w-25};
 const i=Math.max(0,Math.min(rows.length-2,Math.floor((z-rows[0][0])/3))),a=rows[i],b=rows[i+1],t=(z-a[0])/(b[0]-a[0]);
 const lerp=k=>a[k]+(b[k]-a[k])*t;
 const west=lerp(1),east=lerp(2),walkWest=lerp(3),walkEast=lerp(4),roadWestCenter=lerp(5),roadEastCenter=lerp(6);
 return {west,east,walkWest,walkEast,roadWest:Math.min(roadWestCenter-4.8,west-12),roadEast:Math.min(roadEastCenter+4.8,west-.3),roadWestCenter,roadEastCenter};
}
export function walkLimits(z){const p=promenade(z);return {minX:p.walkWest+.9,maxX:Math.min(shoreline(z)[0],p.walkEast)-2}}
export function center(record){
  return record.ring.reduce((a,p)=>[a[0]+p[0]/record.ring.length,a[1]+p[1]/record.ring.length],[0,0]);
}

// The Oriental Pearl OSM building outline includes attached podium structures.
// The tower axis is the CC0 Wikidata Q223207 WGS84 point.
export function towerCenter(record){
 if(record.id==='40778038')return [817.2718,-218.8545];
 return center(record);
}

// The river-side band remains the default. This optional exploration expands
// to the mapped pedestrian outer interval and modeled roadside sidewalk,
// excluding OSM inner rings with a buffer. Road edges remain approximate.
export function plazaIntervals(z){
 const p=promenade(z);
 let allowed=[[p.roadEast+.75,Math.min(shoreline(z)[0],p.east)-2]];
 const cuts=[];
 for(const {ring} of promenadeData.holes){
  for(const sampleZ of [z-.35,z,z+.35]){
   const xs=[];
   for(let i=0;i<ring.length;i++){
    const [a,b]=ring[i],[c,d]=ring[(i+1)%ring.length];
    if(Math.min(b,d)<=sampleZ&&sampleZ<Math.max(b,d))xs.push(a+(sampleZ-b)*(c-a)/(d-b));
   }
   xs.sort((a,b)=>a-b);
   for(let i=0;i+1<xs.length;i+=2)cuts.push([xs[i]-.65,xs[i+1]+.65]);
  }
 }
 for(const [a,b] of cuts){const next=[];for(const [l,h] of allowed){
  if(b<=l||a>=h)next.push([l,h]);else{if(a>l)next.push([l,a]);if(b<h)next.push([b,h]);}
 }allowed=next;}
 return allowed.filter(([a,b])=>b-a>.25);
}
export function plazaContains(x,z){return plazaIntervals(z).some(([a,b])=>x>=a&&x<=b);}
