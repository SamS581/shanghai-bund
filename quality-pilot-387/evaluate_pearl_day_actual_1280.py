"""Actual registered public daylight appearance reserves. Fixed sphere
projection masks from prior world geometry, not image fitting. Both rendered
variants at same corrected camera, no current photo colors in material fit."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=Path('quality-pilot-387');d=p/'pearl-day-1280-actual';src=Path('private-day-holdout');V=json.load(open(src/'manifest.json'))['views'];fix=json.load(open(p/'day-pose-1138/poses-1138-private.json'));G=json.load(open(p/'north-context-mapillary-1214/historic-opposite-1269/pearl-registration-1275-private.json'));cent=np.asarray(G['centersXYZ']);pr=[]
for key in ['held-00','held-03','pearl-eye-day']:
 files=[d/'base'/(key+'-oidn.png'),d/'finish'/(key+'-oidn.png')]
 if not all(x.exists() for x in files):continue
 ims=[Image.open(x).convert('RGB') for x in files];row={'case':key}
 if key.startswith('held-'):
  i=int(key.split('-')[-1]);q=dict(V[i]);q.update(fix[str(i)]);ref=p/'north-day-holdout-473'/('day-held-'+f'{i:02d}'+'-ref.png');ref=Image.open(ref).convert('RGB').resize(ims[0].size,Image.Resampling.LANCZOS);ims=[ref]+ims;A=[np.asarray(x,'f4')/255 for x in ims];w,h=ims[0].size;K=np.array(q['K']);ow,oh=q['size'];K[0]*=w/ow;K[1]*=h/oh;W,x,y,z=q['quatWXYZ'];R=Rotation.from_quat([x,y,z,W]).as_matrix();C=np.asarray(q['cameraWorldM']);regions={}
  t=np.linspace(0,2*np.pi,60,endpoint=False);u=np.linspace(-np.pi/2,np.pi/2,30);P=np.stack(np.broadcast_arrays(np.cos(u)[:,None]*np.cos(t)[None,:],np.sin(u)[:,None],np.cos(u)[:,None]*np.sin(t)[None,:]),-1)
  mask=np.zeros((h,w),'u1')
  for name,cc,rad in zip(['upper','lower'],cent,G['radiiM']):
   xyz=(cc+P*rad-C)@R.T;v=xyz@K.T;v=v[...,:2]/np.maximum(v[...,2,None],1e-5);m=np.zeros((h,w),'u1');cv2.fillConvexPoly(m,cv2.convexHull(np.rint(v.reshape(-1,2)).astype('i4')),1);mask|=m
   if m.any():regions[name]=m.astype(bool)
  regions['sphereUnion']=mask.astype(bool);regions['whole']=np.ones((h,w),bool);row['regions']={}
  for n,M in regions.items():
   if not M.any():continue
   a,b=[float(abs(x[M]-A[0][M]).mean()) for x in A[1:]];row['regions'][n]={'pixels':int(M.sum()),'priorMAE':a,'physicalMAE':b,'relativeImprovementPct':100*(1-b/max(a,1e-8))}
 row['limits']='Current public appearance reserve; geometry poses corrected earlier, no colors used as training for new finish.' if key.startswith('held') else 'Unmatched actual walking-eye view.'
 panel=Image.new('RGB',(1500,420),'#222');dr=ImageDraw.Draw(panel)
 for j,im in enumerate(ims):
  im.thumbnail((500,390));panel.paste(im,(j*500,0));dr.text((j*500+4,393),key+' | '+(['source','prior actual','physical finish actual'] if len(ims)==3 else ['prior actual','physical finish actual'])[j],fill='white')
 pr.append((panel,row))
if pr:
 proof=Image.new('RGB',(1500,len(pr)*420),'#222')
 for i,(im,r) in enumerate(pr):proof.paste(im,(0,i*420))
 proof.save(d/'comparison-1280-private.jpg',quality=94)
(d/'evaluation-1280-public.json').write_text(json.dumps({'rows':[r for _,r in pr],'limits':'Existing fixed geometry and current independent daylight appearance only; historical source textures are representative, modeled physical materials. Not final.'},indent=2));print([r for _,r in pr])
