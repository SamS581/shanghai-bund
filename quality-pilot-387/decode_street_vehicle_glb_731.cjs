// Compatibility conversion of licensed source GLB, no synthesized geometry.
// Decode meshopt and extract KTX2 textures via the official Khronos tool.
const fs=require('fs'),path=require('path'),cp=require('child_process');
const MeshoptDecoder=require('/tmp/bund-vehicle-decoder/node_modules/meshoptimizer/meshopt_decoder.cjs');
const src=process.argv[2],dst=process.argv[3],ktx=process.argv[4];
(async()=>{
 await MeshoptDecoder.ready;
 const buf=fs.readFileSync(src);if(buf.toString('ascii',0,4)!=='glTF')throw Error('not glb');
 let at=12,j=null,bin=null;
 while(at<buf.length){const n=buf.readUInt32LE(at),kind=buf.readUInt32LE(at+4),part=buf.subarray(at+8,at+8+n);if(kind===0x4e4f534a)j=JSON.parse(part.toString('utf8'));if(kind===0x004e4942)bin=part;at+=8+n}
 if(!j||!bin)throw Error('missing chunks');const chunks=[Buffer.from(bin)];let size=bin.length,decoded=0,images=0;
 function append(data){const pad=(-size)&3;if(pad){chunks.push(Buffer.alloc(pad));size+=pad}const off=size;chunks.push(Buffer.from(data));size+=data.length;return off}
 for(const v of j.bufferViews||[]){
  const e=v.extensions?.EXT_meshopt_compression||v.extensions?.KHR_meshopt_compression;if(!e)continue;
  if(e.buffer!==0)throw Error('non-BIN source');const data=Buffer.alloc(e.count*e.byteStride);
  MeshoptDecoder.decodeGltfBuffer(data,e.count,e.byteStride,bin.subarray(e.byteOffset||0,(e.byteOffset||0)+e.byteLength),e.mode,e.filter||'NONE');
  v.buffer=0;v.byteOffset=append(data);v.byteLength=data.length;delete v.extensions.EXT_meshopt_compression;delete v.extensions.KHR_meshopt_compression;if(!Object.keys(v.extensions).length)delete v.extensions;decoded++;
 }
 const tmp=path.dirname(dst);fs.mkdirSync(tmp,{recursive:true});
 for(let i=0;i<(j.images||[]).length;i++){
  const im=j.images[i];if(im.mimeType!=='image/ktx2')continue;
  const v=j.bufferViews[im.bufferView];if(v.buffer!==0||v.byteOffset+v.byteLength>bin.length)throw Error('unsupported image source');
  const kfile=path.join(tmp,path.basename(src)+'-tex-'+i+'.ktx2'),png=path.join(tmp,path.basename(src)+'-tex-'+i+'.png');
  fs.writeFileSync(kfile,bin.subarray(v.byteOffset||0,(v.byteOffset||0)+v.byteLength));
  cp.execFileSync(ktx,['extract','--level','0','--transcode','rgba8',kfile,png],{stdio:'pipe'});
  const p=fs.readFileSync(png);if(p[0]!==137||p.toString('ascii',1,4)!=='PNG')throw Error('not PNG');
  const offset=append(p);im.bufferView=j.bufferViews.length;j.bufferViews.push({buffer:0,byteOffset:offset,byteLength:p.length});im.mimeType='image/png';images++;
 }
 for(const t of j.textures||[]){const e=t.extensions?.KHR_texture_basisu;if(e){t.source=e.source;delete t.extensions.KHR_texture_basisu;if(!Object.keys(t.extensions).length)delete t.extensions}}
 const removed=new Set(['EXT_meshopt_compression','KHR_meshopt_compression','KHR_texture_basisu']);for(const key of ['extensionsRequired','extensionsUsed'])if(j[key])j[key]=j[key].filter(x=>!removed.has(x));
 j.buffers=[{byteLength:size}];let js=Buffer.from(JSON.stringify(j),'utf8');js=Buffer.concat([js,Buffer.alloc((-js.length)&3,32)]);const bb=Buffer.concat([...chunks,Buffer.alloc((-size)&3)]);
 const result=Buffer.alloc(12+8+js.length+8+bb.length);result.write('glTF',0);result.writeUInt32LE(2,4);result.writeUInt32LE(result.length,8);result.writeUInt32LE(js.length,12);result.writeUInt32LE(0x4e4f534a,16);js.copy(result,20);const off=20+js.length;result.writeUInt32LE(bb.length,off);result.writeUInt32LE(0x004e4942,off+4);bb.copy(result,off+8);
 fs.writeFileSync(dst,result);console.log(JSON.stringify({source:path.basename(src),geometryBufferViewsDecoded:decoded,texturesDecoded:images,outBytes:result.length}));
})().catch(e=>{console.error(e.message,e.stderr?.toString());process.exit(1)});
