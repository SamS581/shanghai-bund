import {map,towerCenter} from './geography.js';
// Attach the three separately segmented photographed landmark silhouettes to their
// mapped tower centers and published heights. The captured silhouettes
// remain planar and do not model hidden sides.
const towerIds={'Oriental Pearl':'40778038','World Financial Center':'10691100','Shanghai Tower':'165792123'};
export function geographicTowerLayer(layer,m){
 const id=towerIds[layer.name];if(!id)return null;
 const record=map.east.find(b=>b.id===id);if(!record)return null;
 const [X,Z]=towerCenter(record),dx=X-m.anchor[0],dz=Z-m.anchor[1],distance=Math.hypot(dx,dz),angle=Math.atan2(dz,dx),top=layer.bounds[1],centerX=layer.centerX;
 // Billboards face the original capture (not the moving viewer). A vertical
 // scale correction maps the top row to the tower height, avoiding the
 // entire skyline's former common 1 km distance approximation.
 function position(x,y){
  const h=record.height*(m.baseY-y)/(m.baseY-top),u=(x-centerX)*distance/m.f;
  return [X-u*Math.sin(angle),h,Z+u*Math.cos(angle)];
 }
 return {id,name:layer.name,height:record.height,center:[X,Z],distance,position};
}
