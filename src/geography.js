import data from '../data/bund-osm.json' with {type:'json'};
export const map=data;
export function shoreline(z){
  const rows=map.shoreline;
  const i=Math.max(0,Math.min(rows.length-2,Math.floor((z-rows[0][0])/6)));
  const [a,w,e]=rows[i], [b,w2,e2]=rows[i+1], t=Math.max(0,Math.min(1,(z-a)/(b-a)));
  return [w+(w2-w)*t,e+(e2-e)*t];
}
export function walkLimits(z){const w=shoreline(z)[0];return {minX:w-18,maxX:w-2}}
export function center(record){
  return record.ring.reduce((a,p)=>[a[0]+p[0]/record.ring.length,a[1]+p[1]/record.ring.length],[0,0]);
}

// The Oriental Pearl OSM building outline includes attached podium structures.
// The tower axis is the CC0 Wikidata Q223207 WGS84 point.
export function towerCenter(record){
 if(record.id==='40778038')return [817.2718,-218.8545];
 return center(record);
}
