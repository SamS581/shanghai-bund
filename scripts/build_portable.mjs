// Create a single-file HTML demo: no servers, network assets, or module imports.
// The normal Vite/GitHub repository remains the primary editable source.
import {build} from 'esbuild';
import {readFile,readdir,mkdir,writeFile} from 'node:fs/promises';
import path from 'node:path';
const cwd=process.cwd();
const result=await build({entryPoints:['src/main.js'],bundle:true,write:false,format:'esm',target:'es2022',minify:true,platform:'browser',loader:{'.css':'empty','.json':'json'},define:{'import.meta.env.BASE_URL':'"./"'}});
const js=result.outputFiles[0].text.replace(/<\/script/gi,'<\\/script');
const mime={'.webp':'image/webp','.hdr':'application/octet-stream','.glb':'model/gltf-binary','.gz':'application/octet-stream'};
async function walk(dir){
 const files=[];for(const item of await readdir(dir,{withFileTypes:true})){const p=path.join(dir,item.name);if(item.isDirectory())files.push(...await walk(p));else if(mime[path.extname(p)])files.push(p)}return files;
}
const assets={};
for(const p of await walk('public'))assets[path.relative('public',p).replaceAll(path.sep,'/')]=`data:${mime[path.extname(p)]};base64,${(await readFile(p)).toString('base64')}`;
const css=await readFile('src/style.css','utf8');let html=await readFile('index.html','utf8');
// Callback replacements preserve literal dollar-token sequences in minified JS.
html=html.replace('</head>',()=>`<style>${css}</style></head>`).replace('<script type="module" src="/src/main.js"></script>',()=>`<script>window.__bundAssets=${JSON.stringify(assets)};</script><script type="module">${js}</script>`);
await mkdir('dist',{recursive:true});await writeFile('dist/shanghai-bund-portable.html',html);
console.log('Portable preview created:',path.join(cwd,'dist/shanghai-bund-portable.html'),Buffer.byteLength(html),'bytes');
