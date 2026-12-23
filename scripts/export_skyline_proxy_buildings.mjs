import {map} from '../src/geography.js';
import {resolvedHeight} from '../src/heights.js';
import overture from '../data/overture-context.json' with {type:'json'};
console.log(JSON.stringify([...map.east,...overture.context.filter(b=>b.bank==='east')].map(b=>({id:b.id,ring:b.ring,height:resolvedHeight(b).height}))));
