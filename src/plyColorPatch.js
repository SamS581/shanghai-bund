// Exact color-only alternate for a fixed geometry GraphDECO Gaussian PLY.
// The base position, covariance, orientation and opacity are never changed.
// SH DC patch has three float32 coefficients per vertex. Higher orders use
// the same global float32 multiplier as the offline numpy export.
export function patchVertexPLYColor(bytes,patch,restScale){
 const probe=new TextDecoder('ascii').decode(bytes.subarray(0,Math.min(bytes.length,65536))),hit=/end_header\r?\n/.exec(probe);
 if(!hit||!probe.includes('format binary_little_endian 1.0'))throw Error('Unsupported color patch PLY');
 const header=probe.slice(0,hit.index+hit[0].length),end=header.length,m=/^element vertex (\d+)\r?$/m.exec(header);
 if(!m||(header.match(/^element /gm)||[]).length!==1)throw Error('Expected vertex-only PLY');
 const n=Number(m[1]),props=[...header.matchAll(/^property float(?:32)? (\w+)\r?$/gm)].map(x=>x[1]),stride=props.length*4,idx=['f_dc_0','f_dc_1','f_dc_2'].map(x=>props.indexOf(x));
 const rest=props.map((x,i)=>x.startsWith('f_rest_')?i:-1).filter(i=>i>=0);
 if(!n||idx.some(i=>i<0)||rest.length!==24||patch.length!==n*12||bytes.length!==end+n*stride||!Number.isFinite(restScale))throw Error('Invalid color patch parameters');
 const out=bytes.slice(),dv=new DataView(out.buffer,out.byteOffset,out.byteLength),src=new DataView(patch.buffer,patch.byteOffset,patch.byteLength),scale=Math.fround(restScale);
 for(let i=0;i<n;i++){const start=end+i*stride;for(let k=0;k<3;k++){const value=src.getFloat32(i*12+k*4,true);if(!Number.isFinite(value))throw Error('Nonfinite color');dv.setFloat32(start+idx[k]*4,value,true)}for(const j of rest)dv.setFloat32(start+j*4,Math.fround(dv.getFloat32(start+j*4,true)*scale),true)}
 return out;
}
