"""Actual same-camera sky appearance comparison, two public source reserves.
Fixed conservative source sky masks and two translated walking-eye views;
no source color used to fit candidate. Same other geometry/lighting."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'native-cloud-1326-actual';b=p/'north-clean-1316-actual/clean';S=Path('private-day-holdout');Q=json.load(open(S/'manifest.json'))['views'];P={0:[[0,0],[511,0],[511,24],[475,28],[470,120],[160,130],[120,100],[0,53]],3:[[0,0],[511,0],[511,70],[350,70],[315,75],[285,115],[100,115],[0,61]]};out=Image.new('RGB',(1500,1600),'#222');dr=ImageDraw.Draw(out);rows=[]
for i,k in enumerate(['held-00','held-03','walk-day','walk-translated-day']):
 fs=[b/(k+'-oidn.png'),d/'nativeCloud'/(k+'-oidn.png')]
 if not all(f.exists() for f in fs):continue
 ims=[Image.open(f).convert('RGB') for f in fs];W,H=ims[0].size;A=[np.asarray(z,'f4')/255 for z in ims];row={'case':k,'actual':True,'walkingEye':i>=2}
 if i<2:
  j=int(k.split('-')[-1]);q=Q[j];assert q['role']=='holdout' and q['provenance']=='public';ref=Image.open(S/'holdout/images'/q['name']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS);R=np.asarray(ref,'f4')/255;M=np.zeros((H,W),'u1');cv2.fillPoly(M,[np.rint(np.array(P[j])*[W/512,H/384]).astype('i4')],1);lum=R@np.array([.2126,.7152,.0722]);mask=(M>0)&(lum>.60)&(R.max(-1)-R.min(-1)<.18);mask=cv2.erode(mask.astype('u1'),np.ones((9,9),'u1'))>0;x,y=[float(abs(z[mask]-R[mask]).mean()) for z in A];row.update({'skyPixels':int(mask.sum()),'priorSkyMAE':x,'candidateSkyMAE':y,'relativeImprovementPct':100*(1-y/max(x,1e-8))});ims=[ref]+ims;labels=['source reserve','prior actual','native details actual']
 else:labels=['prior actual walk','native details actual walk'];row['meanAbsChange']=float(abs(A[0]-A[1]).mean())
 for j,im in enumerate(ims):
  im.thumbnail((500,375));out.paste(im,(500*j,i*400));dr.text((500*j+3,i*400+378),k+' '+labels[j],fill='white')
 rows.append(row);print(row,flush=True)
out.save(d/'comparison-1326-private.jpg',quality=94);(d/'evaluation-1326-public.json').write_text(json.dumps({'rows':rows,'limits':'Actual camera-only world angular cloud texture comparison. Lighting/gloss reflect prior map. Public source pose has geometric controls, not color fit; no exact cloud-time reconstruction claimed.'},indent=2))
