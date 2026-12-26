"""Compare actual unique-mesh boundary depth/face-aware projector against
the previous shared-ID projection and baseline. Fixed independent
2026 source region masks already defined by 1187."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/modern-west-night-1187/actual');results=[];panels=[]
for k in ('west-00','west-01'):
 fs=[p/(k+'-ref-undistorted.png')]+[p/v/(k+'-oidn.png') for v in ('base','projected','unique')]
 if not all(x.exists() for x in fs):continue
 I=[Image.open(x).convert('RGB') for x in fs];a=[np.asarray(x,'f4')/255 for x in I];W,H=I[0].size;rows={}
 for mf in p.glob(k+'-*-mask.png'):
  name=mf.name[len(k)+1:-9]
  if 'sky' in name:continue
  M=np.asarray(Image.open(mf))>0
  if not M.any():continue
  d=[float(np.abs(x[M]-a[0][M]).mean()) for x in a[1:]]
  rows[name]={'pixels':int(M.sum()),'baseMAE':d[0],'sharedIDMAE':d[1],'uniqueMeshMAE':d[2],'improvementVsSharedPct':100*(1-d[2]/max(d[1],1e-8))}
 results.append({'case':k,'regions':rows});im=Image.new('RGB',(4*W,H+25),'#222');dr=ImageDraw.Draw(im)
 for j,(i,label) in enumerate(zip(I,('Independent 2026 photo','Physical baseline','Shared pass-ID projection','Separate mesh UID, strict gate'))):im.paste(i,(j*W,0));dr.text((j*W+4,H+4),label,fill='white')
 panels.append(im)
if panels:
 out=Image.new('RGB',(max(i.width for i in panels),sum(i.height for i in panels)));y=0
 for img in panels:out.paste(img,(0,y));y+=img.height
 out.save(p/'comparison-unique-1195-private.jpg',quality=94)
(p/'evaluation-unique-1195-public.json').write_text(json.dumps({'rows':results,'limits':'Same actual authored geometry/cameras, strict distinct mesh identity, source-facing and boundary gates; photograph alignment and 3D fidelity still limited. Photo materials withheld from both references.'},indent=2));print(results)
