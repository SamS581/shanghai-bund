"""Actual renderer evaluation, fixed predeclared masks from 1377 diagnostic."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104';o=d/'extended-native-sky-1375/actual-1379';q=d/'day-coverage-1342/promenade-original-1348/native-towers-1363'
V=json.load(open('private-day-holdout/manifest.json'))['views'];rows=[];keys=['held-00','held-03','held-south','walk-south','walk-north'];proof=Image.new('RGB',(1536,410*len(keys)),'#222');draw=ImageDraw.Draw(proof)
P=[[(0,0),(768,0),(768,26),(700,34),(650,210),(290,210),(230,130),(0,60)],[(0,0),(768,0),(768,89),(662,93),(585,158),(380,180),(0,200)],[(0,0),(768,0),(768,65),(673,75),(580,160),(400,170),(300,143),(205,142),(0,185)]]
for j,key in enumerate(keys):
 f=[o/(key+'-'+v+'-oidn.png') for v in ('base','extended')]
 if not all(z.exists() for z in f):continue
 ims=[Image.open(z).convert('RGB') for z in f];W,H=ims[0].size;A=[np.asarray(z,'f4')/255 for z in ims];row={'case':key,'actual':True,'walkingEye':j>=3,'meanAbsChange':float(abs(A[0]-A[1]).mean())}
 if j<3:
  if j<2:
   t=V[(0,3)[j]];assert t['role']=='holdout';ref=Image.open(Path('private-day-holdout/holdout/images')/t['name']).convert('RGB')
  else:ref=Image.open(q/'south-held-02-ref-private.png').convert('RGB')
  ref=ref.resize((W,H),Image.Resampling.LANCZOS);R=np.asarray(ref,'f4')/255;m=np.zeros((H,W),'u1');cv2.fillPoly(m,[np.rint(np.array(P[j])*[W/768,H/576]).astype('i4')],1);lum=R@np.array([.2126,.7152,.0722]);mask=(m>0)&(lum>.60)&(R.max(-1)-R.min(-1)<.18);mask=cv2.erode(mask.astype('u1'),np.ones((5,5),'u1'))>0;assert mask.sum()>100;ma,mb=[float(abs(z[mask]-R[mask]).mean()) for z in A];row.update({'fixedSkyPixels':int(mask.sum()),'baseSkyMAE':ma,'extendedSkyMAE':mb,'reductionPct':100*(1-mb/max(ma,1e-8))});ims=[ref]+ims;labels=['source reserve','base actual','extended actual']
 else:labels=['base walk actual','extended walk actual']
 for k,(im,lab) in enumerate(zip(ims,labels)):
  im.thumbnail((512,384));proof.paste(im,(k*512,j*410));draw.text((k*512+4,j*410+386),key+' '+lab,fill='white')
 rows.append(row);print(row,flush=True)
proof.save(o/'comparison-1379-private.jpg',quality=94);(o/'evaluation-1379-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual fixed-mask sky appearance tests, no reserve appearance in fitting. Source poses geometry-registered; sky texture is camera-visible only.'},indent=2))
