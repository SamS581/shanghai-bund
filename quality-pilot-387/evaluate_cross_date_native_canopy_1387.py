"""Actual held-out static foliage and translated walking comparison.
Use inherited fixed tree mask for held00, independent source-only fixed
green candidate for held03. No appearance reserve color entering assets."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'day-coverage-1342/sfm-1349/cross-date-canopy-1386/actual-1387';r=p/'day-original-foliage-1341/refs-1345';S=Path('private-day-holdout');V=json.load(open(S/'manifest.json'))['views'];keys=['held-00','held-03','walk-day','walk-translated-day'];rows=[];proof=Image.new('RGB',(1536,1640),'#222');dr=ImageDraw.Draw(proof)
for i,k in enumerate(keys):
 fs=[d/v/(k+'-oidn.png') for v in ['base','infill']]
 if not all(z.exists() for z in fs):continue
 ims=[Image.open(z).convert('RGB') for z in fs];W,H=ims[0].size;A=[np.asarray(z,'f4')/255 for z in ims];row={'case':k,'actual':True,'walkingEye':i>=2,'meanAbsChange':float(abs(A[0]-A[1]).mean())}
 if i<2:
  q=V[int(k[-2:])];assert q['role']=='holdout';ref=Image.open(S/'holdout/images'/q['name']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS);R=np.asarray(ref,'f4')/255
  if i==0: masks={m:np.asarray(Image.open(r/('held-00-'+m+'.png')).convert('L'))>0 for m in ('tree-region','green-interior')}
  else:
   # Fixed source-only left-hand tree region, no candidate image threshold.
   yy,xx=np.mgrid[:H,:W];M=(xx<.42*W)&(yy>.17*H)&(yy<.62*H);green=M&(R[...,1]>R[...,0]*1.035)&(R[...,1]>R[...,2]*1.095)&(R[...,1]>.065);green=cv2.erode(green.astype('u1'),np.ones((5,5),'u1'))>0;masks={'green-interior':green}
  for m,mask in masks.items():
   if mask.sum()<100:continue
   a,b=[float(abs(z[mask]-R[mask]).mean()) for z in A];row[m]={'pixels':int(mask.sum()),'baseMAE':a,'candidateMAE':b,'relativeImprovementPct':100*(1-b/max(a,1e-8))}
  ims=[ref]+ims;labels=['independent source','prior actual','actual canopy infill']
 else:labels=['prior walking','physical canopy infill walking']
 for j,im in enumerate(ims):
  im.thumbnail((512,384));proof.paste(im,(j*512,i*410));dr.text((j*512+4,i*410+386),k+' '+labels[j],fill='white')
 rows.append(row);print(row,flush=True)
proof.save(d/'comparison-1387-private.jpg',quality=94);(d/'evaluation-1387-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual scene comparison. Prior held00 and walking baselines reused from exact 1345 base configuration. Held03 fixed conservative source-only green mask. No individual foliage reconstruction claim.'},indent=2))
