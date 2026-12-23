// Tileable, deterministic multiscale slope field. A sum of periodic wave
// modes avoids the earlier pair of visible sinusoidal stripes.
// These are illustrative surface normals, not measured Huangpu wave data.
export function makeWaveNormalData(n=128){
 let seed=83702;
 const rand=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296);
 const modes=[];
 for(let k=0;k<26;k++){
  const a=rand()*Math.PI*2,frequency=2+k*.46,phase=rand()*Math.PI*2;
  const x=Math.round(Math.cos(a)*frequency),y=Math.round(Math.sin(a)*frequency);
  const l=Math.hypot(x,y)||1,amp=.032*(1-.28*k/26);
  modes.push([x,y,phase,amp*x/l,amp*y/l]);
 }
 const data=new Uint8Array(n*n*4),tau=Math.PI*2;
 for(let y=0;y<n;y++)for(let x=0;x<n;x++){
  let sx=0,sy=0;
  for(const [kx,ky,p,ax,ay] of modes){const wave=Math.sin(tau*(kx*x+ky*y)/n+p);sx+=ax*wave;sy+=ay*wave}
  const norm=Math.hypot(sx,sy,1),i=(y*n+x)*4;
  data[i]=Math.round(127.5*(1+sx/norm));data[i+1]=Math.round(127.5*(1+sy/norm));data[i+2]=Math.round(127.5*(1+1/norm));data[i+3]=255;
 }
 return data;
}
