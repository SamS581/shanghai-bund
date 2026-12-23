import grid from '../data/cnbh-grid.json' with {type:'json'};
import {map,center} from './geography.js';
const arr=Uint8Array.from(atob(grid.pixels),c=>c.charCodeAt(0));
const [lon0,dx,,lat0,,dy]=grid.geotransform;
const [latRef,lonRef]=map.origin;
const mx=111320*Math.cos(latRef*Math.PI/180),mz=111125;
const published={
 '164901932':{height:177,source:'CVU CMBC Tower 2456'},
 '164971466':{height:220,source:'CVU Zhongrong Jasper Tower 1259'},
 '164971470':{height:230.4,source:'CVU BOCOM Financial Towers 718'},
 '448242492':{height:180,source:'CVU Mirae Asset Tower 2345'},
 '520990197':{height:252,source:'CVU Bank of Shanghai Headquarters 836'},
 '965030362':{height:269.1,source:'CVU One Lujiazui 689'}
};
function inPolygon(x,z,ring){
 let inside=false;
 for(let i=0,j=ring.length-1;i<ring.length;j=i++){
  const [xi,zi]=ring[i],[xj,zj]=ring[j];
  if((zi>z)!==(zj>z)&&x<(xj-xi)*(z-zi)/(zj-zi)+xi)inside=!inside;
 }return inside;
}
function gridPos(x,z){return [(lonRef+x/mx-lon0)/dx,(latRef-z/mz-lat0)/dy]}
export function estimateRasterHeight(b){
 const p=b.ring.map(([x,z])=>gridPos(x,z));
 let xmin=Math.max(0,Math.floor(Math.min(...p.map(a=>a[0])))),xmax=Math.min(grid.width-1,Math.ceil(Math.max(...p.map(a=>a[0]))));
 let ymin=Math.max(0,Math.floor(Math.min(...p.map(a=>a[1])))),ymax=Math.min(grid.height-1,Math.ceil(Math.max(...p.map(a=>a[1]))));
 const v=[];
 for(let y=ymin;y<=ymax;y++)for(let x=xmin;x<=xmax;x++){
   if(!inPolygon(x+.5,y+.5,p))continue;
   const q=arr[y*grid.width+x];if(q>0&&q<255)v.push(q);
 }
 if(!v.length){const [x,z]=center(b),[gx,gy]=gridPos(x,z),i=Math.floor(gx),j=Math.floor(gy);if(i>=0&&i<grid.width&&j>=0&&j<grid.height){const q=arr[j*grid.width+i];if(q>0&&q<255)v.push(q)}}
 if(!v.length)return null;v.sort((a,b)=>a-b);
 return v[Math.floor(v.length/2)];
}
export function resolvedHeight(b){
 if(published[b.id])return published[b.id];
 if(b.heightSource!=='estimated')return {height:b.height,source:b.heightSource};
 const sampled=estimateRasterHeight(b);
 if(sampled!==null)return {height:Math.max(3,sampled),source:'CNBH-10m estimate'};
 return {height:b.height,source:'default estimate'};
}
