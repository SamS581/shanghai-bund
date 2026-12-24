import {map} from '../bund-repo/src/geography.js';
import {resolvedHeight} from '../bund-repo/src/heights.js';
import overture from '../bund-repo/data/overture-context.json' with {type:'json'};
const unresolved=new Set(['ovt-54b82ebf-9fac-4284-99ae-c799941e92a2','ovt-6013eccb-2bc0-4b34-8db3-d6858f5c0923']);
const osm=[...map.west.map(b=>({...b,bank:'west'})),...map.east.map(b=>({...b,bank:'east'}))].map(b=>({id:b.id,bank:b.bank,ring:b.ring,originalHeight:b.height,...resolvedHeight(b),context:false}));
const extra=overture.context.filter(b=>!unresolved.has(b.id)).map(b=>({id:b.id,bank:b.bank,ring:b.ring,originalHeight:b.height,...resolvedHeight(b),context:true}));
console.log(JSON.stringify({buildings:[...osm,...extra],sources:['OpenStreetMap ODbL1.0','Overture Maps Foundation 2026-12-16.0 buildings ODbL1.0','CNBH-10m Wanben Wu CC BY4.0','Published discrete tower height facts as documented in data/HEIGHTS.md'],limits:'Existing map and independent height estimates, not surveyed architecture. Omit two disputed museum footprints.'}));
