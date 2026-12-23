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
