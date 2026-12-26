"""Freeze expanded physical promenade ROI on two previously reserved native
camera views, independently of placement. Color/semantic holdout never used
in fitting crowd locations. Report aggregate occupancy only."""
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from pathlib import Path
p=Path('quality-pilot-387');d=p/'wide-edge-crowd-1180';old=p/'route-crowd-990';Q=json.load(open(old/'crowd-holdouts-993-private.json'));D=np.load(d/'wide-occupancy-1180-private.npz');Z=D['Z'];L=D['L'];U=D['U'];m=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']
def ground(x,z):
 a,b,c=m['planeYXZ'];y=a*x+b*z+c
 for q in m['planeBands']:
  lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);a,b,c=q['planeYXZ'];y=y*(1-t)+(a*x+b*z+c)*t
 return y
rows=[];proof=Image.new('RGB',(1280,700),'#222')
for j,q in enumerate(Q):
 k=q['key'];C=np.array(q['cameraWorldM']);R=np.array(q['R']);W,H=q['resolution'];F=W/(2*np.tan(np.deg2rad(q['fovDeg']/2)));sign=-1 if k.startswith('north') else 1
 roi=np.zeros((H,W),np.uint8);edge=np.zeros((H,W),np.uint8)
 for a in np.arange(4,42,1.5):
  z0=C[2]+sign*a;z1=C[2]+sign*(a+1.5)
  if min(z0,z1)<Z[0] or max(z0,z1)>Z[-1]:continue
  for key,M in [('all',roi),('west',edge),('east',edge)]:
   P=[]
   for z in [z0,z1]:
    lo=float(np.interp(z,Z,L));hi=float(np.interp(z,Z,U));sl=float(np.interp(z,Z,D['safeL']));su=float(np.interp(z,Z,D['safeU']))
    if key=='west':hi=sl-.3
    if key=='east':lo=su+.3
    lo+=.25;hi-=.25
    if hi<=lo:continue
    for x in (lo,hi):
     for y in (ground(x,z),ground(x,z)+1.95):P.append([x,y,z])
   if len(P)!=8:continue
   r=(np.array(P)-C)@R.T
   if min(r[:,2])<=.1:continue
   u=r[:,:2]/r[:,2,None]*F+[W/2-.5,H/2-.5];cv2.fillConvexPoly(M,cv2.convexHull(np.rint(u).astype('i4')),255)
 M=roi>0;EM=edge>0;assert M.sum()>1500
 person=np.asarray(Image.open(old/(k+'-people-993-private.png')))>0;rgb=Image.open(old/(k+'-native-993-private.png')).convert('RGB')
 Image.fromarray(roi).save(d/(k+'-wide-roi-private.png'));Image.fromarray(edge).save(d/(k+'-edge-roi-private.png'))
 row=dict(q);row.update({'wideROIPixels':int(M.sum()),'wideSourcePersonPixels':int((person&M).sum()),'wideSourceCoverage':float(person[M].mean()),'edgeROIPixels':int(EM.sum()),'edgeSourceCoverage':float(person[EM].mean())});rows.append(row)
 a=np.array(rgb);t=a.copy();t[~M]=t[~M]//4;t[EM]=np.uint8(.74*t[EM]+.26*np.array([40,180,170]));proof.paste(rgb,(0,350*j));proof.paste(Image.fromarray(t),(640,350*j));draw=ImageDraw.Draw(proof);draw.text((0,350*j+323),k+' independent source',fill='white');draw.text((640,350*j+323),'wide ROI; edge region teal (image projection overlap possible)',fill='white')
(d/'wide-holdouts-1182-private.json').write_text(json.dumps(rows,indent=2));pub={'views':[{'key':q['key'],'wideROIPixels':q['wideROIPixels'],'wideSourceCoverage':q['wideSourceCoverage'],'edgeROIPixels':q['edgeROIPixels'],'edgeSourceCoverage':q['edgeSourceCoverage']} for q in rows],'limits':'Fixed world-projected full promenade volume and outside-navigation side subvolume over 4–42m. Regions may overlap in image; aggregate person-class coverage only. Whole-photo holds excluded from placement.'};(d/'wide-holdouts-1182-public.json').write_text(json.dumps(pub,indent=2));proof.save(d/'wide-holdouts-1182-proof-private.jpg',quality=92);print(json.dumps(pub,indent=2))
