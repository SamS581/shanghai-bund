"""Visual inspection of a small static cluster near manually authored 887.
The 971 tracks do not carry observation visibility. Overlays therefore mark
projected world positions, not asserted matches in every displayed image.
No geometry edits or new fitting are made."""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'west-long-baseline-971'
data=np.load(d/'static-west-tracks-private.npz');X=data['positions']
sel=(X[:,0]>-172)&(X[:,0]<-143)&(X[:,2]>358)&(X[:,2]<391)&(X[:,1]>50)&(X[:,1]<80)
X=X[sel];Q=data['quality'][sel]
fit=json.load(open(p/'bund-center-871/neighbor-fit-886-public.json'));C=np.array(fit['tracks']['frontCornerUpperGlass']['worldM'])
N=np.array([.23,.973]);N/=np.linalg.norm(N);W=np.array([-N[1],N[0]])
D=X[:,[0,2]]-C[[0,2]];e=D@W;t=D@N
poses=[q for q in json.load(open('capture/poses.json'))['poses'] if q['role']=='train']
keys=[]
for z in np.r_[np.linspace(5,100,9),np.linspace(155,287,12)]:
 q=min(poses,key=lambda q:abs(q['cameraLocalM'][2]-z))
 if q['id'] not in [r['id'] for r in keys]:keys.append(q)
fw=np.array([-np.cos(np.deg2rad(11)),np.sin(np.deg2rad(11)),0]);rr=np.cross(fw,[0,1,0]);rr/=np.linalg.norm(rr);dd=np.cross(fw,rr);R=np.stack([rr,dd,fw]);f=800/(2*np.tan(np.deg2rad(49)))
grid=Image.new('RGB',(800,3*500),'#202020')
for j,i in enumerate([9,14,20]):
 im=Image.open(d/f'train-{i}-private.jpg').convert('RGB');dr=ImageDraw.Draw(im)
 v=(X-np.array(keys[i]['cameraLocalM']))@R.T;uv=v[:,:2]/v[:,2:]*f+[400-.25,240-.25]
 for k,(x,y) in enumerate(uv):
  if v[k,2]>0 and 0<=x<800 and 0<=y<480:
   c='#ffad34' if e[k]<-0.5 else '#23e8d0';dr.ellipse((x-3,y-3,x+3,y+3),outline=c,width=2)
   dr.text((x+4,y-5),str(k+1),fill=c,stroke_width=1,stroke_fill='black')
 grid.paste(im,(0,j*500));ImageDraw.Draw(grid).text((5,j*500+482),f'Camera {i}: projected point locations only; orange = beyond modeled east face',fill='white')
grid.save(d/'neighbor-inspection-973-private.jpg',quality=90)
report={'points':len(X),'medianReprojectionPx':float(np.median(Q[:,2])),'medianLongitudinalBaselineM':float(np.median(Q[:,1])),'eastOfNominalFaceOverHalfMeter':int((e<-.5).sum()),'projectedLocalRangeM':{'e':[float(e.min()),float(e.max())],'t':[float(t.min()),float(t.max())],'height':[float(X[:,1].min()),float(X[:,1].max())]},'limits':'Tracks are not independent whole-photo validation. Different architectural elements and possible occlusions; do not move existing 887 body using an undifferentiated cluster.'}
(d/'neighbor-inspection-973-public.json').write_text(json.dumps(report,indent=2));print(report)
