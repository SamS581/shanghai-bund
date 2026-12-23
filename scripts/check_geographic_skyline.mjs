import assert from 'node:assert/strict';
import {geographicTowerLayer} from '../src/geographicSkyline.js';
import day from '../data/reconstruction/pudong-proxy.json' with {type:'json'};
import stereo from '../data/reconstruction/pudong-stereo-proxy.json' with {type:'json'};
import night from '../data/reconstruction/pudong-night-proxy.json' with {type:'json'};
const reports=[];
for(const m of [{...day,layers:stereo.layers},night]){
 const layers=m.layers.map(l=>[l,geographicTowerLayer(l,m)]).filter(([,g])=>g);
 assert(layers.length===3);
 for(const [l,g] of layers){
  const top=g.position(l.centerX,l.bounds[1]),ground=g.position(l.centerX,m.baseY),baseAngle=Math.atan((l.centerX-480)/m.f)+m.heading;
  const oldTop=[m.anchor[0]+1000/Math.cos(baseAngle-m.heading)*Math.cos(baseAngle),1000/Math.cos(baseAngle-m.heading)*(m.baseY-l.bounds[1])/m.fy,m.anchor[1]+1000/Math.cos(baseAngle-m.heading)*Math.sin(baseAngle)];
  assert(Math.abs(top[1]-g.height)<1e-9&&Math.abs(ground[1])<1e-9);
  assert(Math.hypot(top[0]-g.center[0],top[2]-g.center[1])<1e-9);
  reports.push({name:g.name,height:g.height,legacyWideBaselineHeight:Math.round(oldTop[1]),legacyWideBaselineHorizontalErrorM:Math.round(Math.hypot(top[0]-oldTop[0],top[2]-oldTop[2]))});
 }
}
console.log(reports);
