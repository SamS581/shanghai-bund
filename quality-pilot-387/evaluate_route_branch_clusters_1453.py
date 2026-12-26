"""Actual route canopy appearance-reserve static green/sky RGB and
translated walking tests. No reserve appearance used to fit geometry."""
import json,numpy as np
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/route-native-canopy-1410');d=p/'actual-1453';r=p/'holdout-1415';Q={q['case']:q for q in json.load(open(r/'cases-private.json'))};keys=list(Q)+['walk-north-day','walk-central-dusk','walk-south-night','walk-plaza-day'];rows=[];imgs=[]
for k in keys:
 fs=[d/(k+'-'+v+'-oidn.png') for v in ['off','infill']]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];A=[np.asarray(z,'f4')/255 for z in ims];row={'case':k,'actual':True,'walkingEye':k not in Q,'meanAbsChange':float(abs(A[0]-A[1]).mean())}
 if k in Q:
  ref=Image.open(r/(k+'-ref-private.png')).convert('RGB');R=np.asarray(ref,'f4')/255
  for key in ['veg','sky','static']:
   m=np.asarray(Image.open(r/(k+'-'+key+'-mask.png')))>0
   if m.sum()<100:continue
   a,b=[float(abs(z[m]-R[m]).mean()) for z in A];row[key]={'fixedPixels':int(m.sum()),'baseMAE':a,'infillMAE':b,'relativeImprovementPct':100*(1-b/max(a,1e-8))}
  ims=[ref]+ims;labs=['actual whole-photo reserve','prior actual','branch-linked cluster actual']
 else:labs=['prior actual walking','physical infill walking']
 rows.append(row);imgs.append((k,ims,labs));print(row,flush=True)
proof=Image.new('RGB',(1536,max(1,len(imgs))*410),'#222');g=ImageDraw.Draw(proof)
for i,(k,ims,labs) in enumerate(imgs):
 for j,(im,label) in enumerate(zip(ims,labs)):
  im.thumbnail((512,384));proof.paste(im,(j*512,i*410));g.text((j*512+4,i*410+387),k+' '+label,fill='white')
proof.save(d/'comparison-1453-private.jpg',quality=94);(d/'evaluation-1453-public.json').write_text(json.dumps({'rows':rows,'limits':'Fixed semantic source-only vegetation and sky masks. Actual scene baseline vs physical infill and translated eye positions; no exact leaf or photorealism claim.'},indent=2))
