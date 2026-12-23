import {chromium} from '@playwright/test';import {pathToFileURL} from 'node:url';import path from 'node:path';import {mkdir} from 'node:fs/promises';
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROMIUM_PATH||undefined,args:['--no-sandbox','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
try{
 const p=await browser.newPage({viewport:{width:1100,height:733}}),errors=[],ext=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});p.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.error(m.text().slice(0,400));}});p.on('request',r=>{if(/^https?:/.test(r.url()))ext.push(r.url())});await mkdir('test-results',{recursive:true});const url=pathToFileURL(path.resolve('dist/shanghai-bund-preview.html')).href;
 for(const [name,query] of [['day','realism=1&skylineCapture=1&skylineStereo=1&quality=low'],['night','realism=1&weather=night&skylineCapture=1&quality=low'],['north','northDeck=1&quality=low'],['south','southView=1&quality=low'],['lion','lionClose=1&quality=low']]){
  await p.goto(url+'?capture=1&crowd=off&'+query);
  await p.waitForFunction(()=>window.__bund?.realismStats&&document.querySelector('#status').textContent.includes('Walkable'),undefined,{timeout:180000});
  const st=await p.evaluate(()=>({s:document.querySelector('#status').textContent,hidden:document.querySelector('#studies').hidden,north:window.__bund.northernStats(),boats:window.__bund.boatStats(),deck:window.__bund.deckStats(),lion:window.__bund.lionStats(),skyline:!!window.__bund.skylineStats()}));
  console.log(name,JSON.stringify(st));if(!st.hidden||!st.north.textured||!st.boats.realVessels||!st.deck)throw Error(JSON.stringify(st));
  if((name==='day'||name==='night')&&!st.skyline)throw Error('Missing skyline capture');
  if(name==='north'&&!st.s.includes('122 m'))throw Error('Wrong north deck bounds');
  if(name==='lion'&&!st.lion)throw Error('Missing captured lions');
  await p.evaluate(()=>document.body.classList.add('reference'));await p.screenshot({path:'test-results/compact-'+name+'.png',timeout:120000});
 }
 await p.goto(url+'?capture=1&panoramaStudy=1&panoLayered=1');await p.waitForFunction(()=>window.__bundlePanorama?.stats?.layered,undefined,{timeout:180000});await p.evaluate(()=>{window.__bundlePanorama.camera.position.set(3,0,0);window.__bundlePanorama.step();document.body.classList.add('reference')});await p.screenshot({path:'test-results/compact-photoplaza.png',timeout:120000});
 if(errors.length||ext.length)throw Error(JSON.stringify({errors,ext}));console.log('Six compact preview modes rendered fully offline.');
}finally{await browser.close()}
