"""Generate reproducible day-only pavement loader patch for prebundled viewer.
Source equivalents remain in src/groundTileStream.js and photorealViewer.js."""
import argparse,json,pathlib,shutil
p=argparse.ArgumentParser();p.add_argument('release',type=pathlib.Path);p.add_argument('patch',type=pathlib.Path);p.add_argument('out',type=pathlib.Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);(a.out/'Full-scene').mkdir(exist_ok=True)
s=(a.release/'Bund-quality-viewer.html').read_text()
def edit(old,new):
 global s
 assert s.count(old)==1,(old,s.count(old));s=s.replace(old,new)
edit('this.coherentTiles=new Map((i?.tiles??[]).map(s=>[s.tile,s])),this.tiles=','this.coherentTiles=new Map((i?.tiles??[]).map(s=>[s.tile,s])),this.groundMode="dusk",this.tiles=')
edit('await this.read(g?.file??A.file),{imageOrientation:"flipY"}','await this.read((this.groundMode==="day"?g?.dayFile:null)??g?.file??A.file),{imageOrientation:"flipY"}')
edit('async setCoherent(A,I){let g=!!A&&!!this.coherentMeta;', 'async setGroundMode(A,I){let g=(this.groundMode==="day")!==(A==="day");this.groundMode=A;if(!g||!this.coherent)return;await Promise.allSettled([...this.pending.values()]);for(let [C,B] of this.loaded)if(this.coherentTiles.get(C)?.dayFile){this.remove(B);this.loaded.delete(C)}this.sig=null;await this.update(I)}async setCoherent(A,I){let g=!!A&&!!this.coherentMeta;')
edit('Qg?.setTint(A?.groundTint,A?.groundLampFit),co?.setTint(A?.groundTint,A?.groundLampFit)','Qg?.setTint(A?.groundTint,A?.groundLampFit),await Qg?.setGroundMode(Q,QA.position.z+xA.z),co?.setTint(A?.groundTint,A?.groundLampFit)')
(a.out/'Bund-quality-viewer.html').write_text(s)
m=json.load(open(a.release/'Full-scene/scene-manifest.json'));r=json.load(open(a.patch/'report.json'))
for v in r['tiles']:
 t=next(t for t in m['coherentPavement']['tiles'] if t['tile']==v['tile']);assert t['file']==v['original'];t['dayFile']=v['file'];shutil.copy2(a.patch/v['file'],a.out/'Full-scene'/v['file'])
(a.out/'Full-scene/scene-manifest.json').write_text(json.dumps(m,separators=(',',':')))
print([r['file'] for r in r['tiles']])
