"""Remove duplicate splats in the open river-side promenade strip. A layer
ablation showed these fragments come from near splats, not the distant field.
The independently fitted pavement, rail and lamp geometry remains. This is
a scene-assembly choice, not a claim that each discarded point was dynamic."""
import json,zipfile,numpy as np
from pathlib import Path
out=Path('east-walkway-clean-278');out.mkdir(exist_ok=True);z=zipfile.ZipFile('Bund-Integrated-267-Playable-Preview.zip');m=json.loads(z.read('Full-scene/scene-manifest.json'));r=json.load(open('bund-progress/data/reconstruction/mapillary-route-490.json'));C=np.array(m['splat']['routePointsM']);C=C[np.argsort(C[:,2])];g=r['ground'];rows=[]
for t in m['splat']['tiles']:
 if t['kind']!='near':continue
 b=z.read('Full-scene/'+t['file']);e=b.index(b'end_header\n')+len(b'end_header\n');names=[s.split()[-1] for s in b[:e].decode().splitlines() if s.startswith('property float ')];a=np.frombuffer(b[e:],'<f4').reshape(-1,len(names));P=a[:,[names.index(k) for k in ['x','y','z']]]+np.asarray(t['originM']);x,y,Z=P.T;dx=x-np.interp(Z,C[:,2],C[:,0]);A,B,D=g['planeYXZ'];gy=A*x+B*Z+D
 for q in g['planeBands']:
  A,B,D=q['planeYXZ'];l,h=q['blendZ'];v=np.clip((Z-l)/(h-l),0,1);w=v*v*(3-2*v);gy=gy*(1-w)+(A*x+B*Z+D)*w
 h=y-gy
 # Preserve west vegetation/fixtures, historic skyline, river beyond local
 # rail, and everything taller than the reconstructed lamps. The expanded central walk and river-side strip includes duplicate moving fragments; measured west border remains beyond the conservative -4 m cutoff.
 north=r['railNorthExtension']['nodes'];south=r['railExtension']['nodes'];nodes=north if False else None
 n=np.interp(Z,[q['zM'] for q in north],[q['offsetM'] for q in north]);s=np.interp(Z,[q['zM'] for q in south],[q['offsetM'] for q in south]);rail=np.where(Z<north[-1]['zM'],n,np.where(Z>12,s,6.0))
 candidate=(dx>-4.0)&(dx<np.clip(rail+5.0,7.0,16.0))&(h>-.8)&(h<5.6)
 old=np.frombuffer(z.read('Full-scene/'+t['baseKeepMask']),np.uint8).copy() if t.get('baseKeepMask') else np.ones(len(P),np.uint8);mask=old.copy();mask[candidate]=0
 f=t['id']+'-east-wide-mask.bin';mask.tofile(out/f);row={'id':t['id'],'inputPoints':len(P),'removed':int(old.sum()-mask.sum()),'baseKeepMask':f,'baseKeptPoints':int(mask.sum())}
 if t.get('historicDuskMask'):
  hm=np.frombuffer(z.read('Full-scene/'+t['historicDuskMask']),np.uint8);combined=hm&mask;f=t['id']+'-historic-east-wide-mask.bin';combined.tofile(out/f);row.update(historicDuskMask=f,historicDuskPoints=int(combined.sum()),removedHistoric=int(hm.sum()-combined.sum()))
 rows.append(row);print(row['id'],row['removed'])
report={'source':'Verified near-layer ablation plus route/rail fitted geometry','rows':rows,'totalRemoved':sum(q['removed'] for q in rows),'limits':'Removed near splats in open river-side strip; actual photogrammetric points may be discarded, with independently fitted geometry retained and optional simulated crowd. Not a semantic classification claim.'};json.dump(report,open(out/'report.json','w'),indent=2);print(report['totalRemoved'])
