import {build} from 'esbuild';
import {readFile,writeFile,mkdir} from 'node:fs/promises';
const b=await build({entryPoints:['src/photorealViewer.js'],bundle:true,write:false,format:'iife',minify:true,platform:'browser',target:'es2022',define:{'import.meta.url':'"file:///bund-inline/viewer.js"'}});
const html=(await readFile('quality-viewer.html','utf8')).replace('<script type="module" src="/src/photorealViewer.js"></script>',()=>'<script>'+b.outputFiles[0].text.replaceAll('</script','<\\/script')+'</script>');
await mkdir('dist-quality',{recursive:true});await writeFile('dist-quality/Bund-quality-viewer.html',html);console.log(Buffer.byteLength(html),'standalone HTML bytes');
