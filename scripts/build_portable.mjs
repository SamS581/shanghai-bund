// Create a single-file HTML demo: no servers, network assets, or module imports.
// The normal Vite/GitHub repository remains the primary editable source.
import {build} from 'esbuild';
import {readFile,readdir,mkdir,open,stat} from 'node:fs/promises';
import path from 'node:path';
const cwd=process.cwd(),preview=process.argv.includes('--preview');
const result=await build({entryPoints:['src/main.js'],bundle:true,write:false,format:'esm',target:'es2022',minify:true,platform:'browser',loader:{'.css':'empty','.json':'json'},define:{'import.meta.env.BASE_URL':'"./"'},plugins:preview?[{name:'compact-preview',setup(build){build.onLoad({filter:/[\\/]src[\\/]main\.js$/},async args=>{
 let source=await readFile(args.path,'utf8');
 // Exclude only independent technical diagnostics; keep all main scene
 // geometry, landmarks, deck, photographic skyline and lion close-ups.
 source=source.replace(/else if\(params\.get\('neuralStudy'\).*?else\{/s,'else{');
 for(const [active,expr] of [['capturedFacade',/const capturedFacade=[^;]+;/],['denseCapture',/const denseCapture=[^;]+;/],['correctedOverlay',/const correctedOverlay=[^;]+;/],['videoOverlay',/const videoOverlay=[^;]+;/]])source=source.replace(expr,'const '+active+'=false;');
 source=source.replace(/^if\(correctedOverlay\)\{const \{buildCorrectedStreetGeometry\}.*$/m,'');
 source=source.replace(/if\(videoOverlay\)\{const \{buildVideoWalkGeometry,videoWalkData\}.*?\}\}/s,'');
 source=source.replace(/if\(capturedFacade\)\{const \{buildCapturedFacade\}.*?;\}/s,'');
 // Prevent mode links from opening omitted data in the compact artifact.
 source=source.replace("const referenceName=params.get('reference');","document.querySelector('#studies').hidden=true;const referenceName=params.get('reference');");
 source=source.replace("location.search='?lionStudy=1'","location.search='?lionClose=1'");
 return {contents:source,loader:'js',resolveDir:path.dirname(args.path)};
 });}}]:[]});
const js=result.outputFiles[0].text.replace(/<\/script/gi,'<\\/script');
const mime={'.webp':'image/webp','.hdr':'application/octet-stream','.glb':'model/gltf-binary','.gz':'application/octet-stream'};
async function walk(dir){
 const files=[];for(const item of await readdir(dir,{withFileTypes:true})){const p=path.join(dir,item.name);if(item.isDirectory())files.push(...await walk(p));else if(mime[path.extname(p)])files.push(p)}return files;
}
// Emit each data URI directly to the file below rather than retaining all
// base64 strings and the concatenated HTML in Node's heap.
const assetFiles=[];
for(const p of await walk('public')){const key=path.relative('public',p).replaceAll(path.sep,'/');if(preview&&(key==='panorama/bund-2018-hd.webp'||/^(video|neural)\//.test(key)||/^models\/walker-.*-lod1\.glb$/.test(key)))continue;assetFiles.push([key,p,mime[path.extname(p)]]);}
for(const [name,type] of [['basis_transcoder.js','text/javascript'],['basis_transcoder.wasm','application/wasm']])assetFiles.push(['decoder/'+name,'node_modules/three/examples/jsm/libs/basis/'+name,type]);
const css=await readFile('src/style.css','utf8');let html=await readFile('index.html','utf8');
const notices=(await readFile('docs/DECODER_LICENSES.txt','utf8')).replace(/--/g,'- -');
html=html.replace('</head>',()=>`<!-- Third party decoder notices
${notices}
-->
</head>`);
// Callback replacements preserve literal dollar-token sequences in minified JS.
html=html.replace('</head>',()=>`<style>${css}</style></head>`).replace('<script type="module" src="/src/main.js"></script>',()=>`<script>window.__bundCompact=${preview?'true':'false'};window.__bundAssets=__BUND_STREAM_ASSETS__;</script><script type="module">${js}</script>`);
if(preview){html=html.replace('Waterfront study ·','Compact waterfront preview ·');html=html.replace('<button id="lion-study">HSBC bronze lions study</button>','').replace('<button id="flower-walk">Lower promenade flower wall</button>','').replace('<button id="north-deck">North plaza deck</button>','<button id="north-deck">North plaza deck</button><button id="flower-walk">Measured lower promenade</button><button id="lion-study">HSBC bronze lions close-up</button>');}
const file=preview?'dist/shanghai-bund-preview.html':'dist/shanghai-bund-portable.html';await mkdir('dist',{recursive:true});const [prefix,suffix]=html.split('__BUND_STREAM_ASSETS__');if(!suffix)throw Error('Missing asset placeholder');const fd=await open(file,'w');try{await fd.writeFile(prefix+'{');let comma='';for(const [key,p,type] of assetFiles){const uri='data:'+type+';base64,'+(await readFile(p)).toString('base64');await fd.writeFile(comma+JSON.stringify(key)+':'+JSON.stringify(uri));comma=',';}await fd.writeFile('}'+suffix);}finally{await fd.close();}
console.log('Portable preview created:',path.join(cwd,file),(await stat(file)).size,'bytes');
