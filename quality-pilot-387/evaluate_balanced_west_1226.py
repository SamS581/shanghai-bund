"""Two independent 2026 modern source comparisons: prior physical base,
old projected and new HSBC physical-only warm lighting with Customs
projection retained. No reference values were fitted."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/modern-west-night-1187/actual');rows=[];panels=[]
for k in ('west-00','west-01','west-02'):
 paths=[p/(k+'-ref-undistorted.png')]+[p/v/(k+'-oidn.png') for v in ('base',('projected' if k=='west-02' else 'raisedWest'),'balancedWest')]
 if not all(x.exists() for x in paths):continue
 I=[Image.open(x).convert('RGB') for x in paths];a=[np.asarray(x,'f4')/255 for x in I];W,H=I[0].size;row={'case':k,'comparisonBaseline':'projected (fresh physical-dome pose)' if k=='west-02' else 'raised','regions':{}}
 for f in p.glob(k+'-*-mask.png'):
  n=f.name[len(k)+1:-9]
  if 'sky' in n:continue
  M=np.asarray(Image.open(f))>0
  if not M.any():continue
  v=[float(np.abs(x[M]-a[0][M]).mean()) for x in a[1:]]
  row['regions'][n]={'baseMAE':v[0],'raisedMAE':v[1],'balancedMAE':v[2],'improvementVsRaisedPct':100*(1-v[2]/max(v[1],1e-8)),'physicalNearClippedFraction':float((a[3][M].max(1)>.96).mean())}
 rows.append(row);im=Image.new('RGB',(W*4,H+23),'#222');dr=ImageDraw.Draw(im)
 for j,(x,label) in enumerate(zip(I,['Independent 2026 source','Prior physical base','Raised dome lights','Soft balanced dome lights'])):im.paste(x,(j*W,0));dr.text((j*W+4,H+4),label,fill='white')
 panels.append(im)
if panels:
 out=Image.new('RGB',(max(i.width for i in panels),sum(i.height for i in panels)));y=0
 for i in panels:out.paste(i,(0,y));y+=i.height
 out.save(p/'comparison-balanced-1226-private.jpg',quality=94)
(p/'evaluation-balanced-1226-public.json').write_text(json.dumps({'rows':rows,'limits':'Independent modern photo appearance, approximated physical color and power from training sources; no absolute photometry or actual fixture placement.'},indent=2));print(rows)
