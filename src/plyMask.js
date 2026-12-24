// Exact vertex-record filter for standard binary little-endian vertex-only PLY.
// The dusk façade mask stores one keep byte per source vertex, avoiding a
// second copy of each unchanged Gaussian parameter in the offline package.
export function filterVertexPLY(bytes,mask,expectedCount){
 const probe=new TextDecoder('ascii').decode(bytes.subarray(0,Math.min(bytes.length,65536)));
 const hit=/end_header\r?\n/.exec(probe);if(!hit)throw Error('Unsupported PLY header');
 const end=hit.index+hit[0].length, header=probe.slice(0,end);
 if(!header.includes('format binary_little_endian 1.0')||(header.match(/^element /gm)||[]).length!==1)throw Error('Expected vertex-only binary PLY');
 const m=/^element vertex (\d+)\r?$/m.exec(header);if(!m)throw Error('Missing vertex element');
 const n=Number(m[1]),stride=(bytes.length-end)/n;if(n!==mask.length||!Number.isInteger(stride)||stride<=0)throw Error('Historic tile mask/PLY mismatch');
 let count=0;for(const v of mask){if(v!==0&&v!==1)throw Error('Invalid historic keep byte');count+=v}
 if(!count||(expectedCount!==undefined&&count!==expectedCount))throw Error('Historic tile kept-count mismatch');
 const h=new TextEncoder().encode(header.replace(/^element vertex \d+/m,'element vertex '+count));
 const out=new Uint8Array(h.length+count*stride);out.set(h);let dest=h.length, i=0;
 while(i<n){while(i<n&&mask[i]===0)i++;const start=i;while(i<n&&mask[i]===1)i++;if(i>start){out.set(bytes.subarray(end+start*stride,end+i*stride),dest);dest+=(i-start)*stride}}
 if(dest!==out.length)throw Error('Historic tile size mismatch');return out;
}
