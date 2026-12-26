"""Actual physical render check with fixed independent source masks.
Mode-specific anchored fixture selection requires actual photo error
and no unconvincing duplicate/occlusion in novel walking views.
"""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/wayfinding-1425');r=p/'appearance-reserve-1432';d=p/'actual-1432';Q={q['case']:q for q in json.load(open(r/'cases-1432-private.json'))};rows=[];images=[]
for k in list(Q)+['directory-03-walk-night','directory-33-walk-day']:
 f=[d/(k+'-'+v+'-oidn.png') for v in ('off','on')]
 if not all(x.exists() for x in f):continue
 B,A=[np.asarray(Image.open(x).convert('RGB'),'f4')/255 for x in f];q={'case':k,'actual':True,'walkingEye':k not in Q,'meanAbsChange':float(abs(A-B).mean())}
 if k in Q:
  ref=Image.open(r/(k+'-ref-private.png')).convert('RGB');R=np.asarray(ref,'f4')/255;metrics={}
  for lab in ('panel','context'):
   M=np.asarray(Image.open(r/(k+'-'+lab+'-mask.png'))) >0
   if M.sum()<200:continue
   b=float(abs(B[M]-R[M]).mean());a=float(abs(A[M]-R[M]).mean());metrics[lab]={'pixels':int(M.sum()),'priorMAE':b,'candidateMAE':a,'reductionPct':100*(1-a/max(b,1e-8))}
  q.update({'candidateAxis':Q[k]['candidateAxis'],'fixedMetrics':metrics});images.append((k,[ref]+[Image.fromarray(np.uint8(x*255+.5)) for x in (B,A)],['actual whole-photo reserve','prior physical','candidate physical']))
 else:images.append((k,[Image.fromarray(np.uint8(x*255+.5)) for x in (B,A)],['prior walking view','candidate walking view']))
 rows.append(q);print(q,flush=True)
proof=Image.new('RGB',(1536,max(1,len(images))*385),'#222');g=ImageDraw.Draw(proof)
for i,(k,ims,labs) in enumerate(images):
 for j,(a,l) in enumerate(zip(ims,labs)):
  a.thumbnail((512,350));proof.paste(a,(j*512,i*385));g.text((j*512+4,i*385+353),k+' '+l,fill='white')
proof.save(d/'wayfinding-actual-proof-1432-private.jpg',quality=94);(d/'wayfinding-actual-1432-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual complete independent source/translated physical render comparisons. Fixed panel/context masks, observed source texture and inferred cabinet. Metrics do not alone certify geometry or realism; visual approval required.'},indent=2))
