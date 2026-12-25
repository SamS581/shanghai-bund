"""Diagnose public pedestrian photographs previously calibrated mostly against
far skyline. Fit camera center and small pitch/yaw corrections using two lamp
heads/caps and one landmark tip; freeze other lamp heads and distant tower
roof for geometric validation. No image colors are fitted. These are
registration-control views, not fully untouched whole-photo geometry tests.
The lamp caps and shade extents are estimated, so this is a pose candidate,
not a surveyed source pose. Re-render both comparison arms at same pose.
"""
from pathlib import Path
import json,numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from PIL import Image,ImageDraw,ImageFont
p=Path('quality-pilot-387');d=p/'north-day-holdout-473';out=p/'day-pose-1138';out.mkdir(exist_ok=True)
m=json.load(open('private-day-holdout/manifest.json'))['views'];L={q['name']:q for q in json.load(open(p/'rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open(p/'lamp-pier-493-scene-report.json'))['supportSizes']};scene=json.load(open('release382/Full-scene/scene-manifest.json'))
# Manual lamp head/cap centers at 512x384 source reference. First two of
# each sequence are correspondence controls; all further lamp heads reserve.
obs={0:[[422.6,150.5],[317.6,171.6],[271.2,181.3]],3:[[229.1,133.6],[125.8,162.4],[79.7,175.2],[56.3,183.9]]}
caps={0:[[426,198.3],[319,198.5]],3:[[231,206],[127,201.5]]}
pearl={0:[497,36],3:[330,91]};magnolia={0:[294,157.5],3:[183,157.5]}
# The Pearl tip is an approximate landmark using prior triangulated axis
# and published 468m height, relative to mapped -3.4m base. Magnolia roof
# uses original mapped top center from independent 1029 geometry export.
F=np.array([[*scene['pearlLandmark']['axisXZ'][:1],464.6,scene['pearlLandmark']['axisXZ'][1]],[711.3,316.6,-1289.3]])
def gy(x,z):
 a,b,c=scene['pavement']['planeYXZ'];g=a*x+b*z+c
 for q in scene['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return float(g)
rows=[];poses={};proof=Image.new('RGB',(1536,840),'#222');dr=ImageDraw.Draw(proof);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',19)
for row,i in enumerate((0,3)):
 q=m[i];assert q['role']=='holdout' and q['provenance']=='public';C=np.array(q['cameraWorldM']);K=np.array(q['K']);K[:2]/=3.;w,x,y,z=q['quatWXYZ'];R=Rotation.from_quat([x,y,z,w]).as_matrix();uv=np.array(obs[i]);P=[];B=[]
 for j in range(len(uv)):
  key=f'lamp pole.{6+j:03d}';l=L[key];a,b=np.array(l['lo']),np.array(l['hi']);P.append([(a[0]+b[0])/2,b[2]+.35,-(a[1]+b[1])/2]);B.append([P[-1][0],a[2]+H[key],P[-1][2]])
 P=np.array(P);B=np.array(B)
 def rot(c):return Rotation.from_euler('xy',c[3:5],degrees=True).as_matrix()@R
 def project(p,c):
  x=(p-c[:3])@rot(c).T@K.T;return x[:,:2]/x[:,2:]
 def err(c):return np.r_[(project(P,c)[:2]-uv[:2]).ravel(),(project(B,c)[:2]-caps[i]).ravel(),(project(F,c)[0]-pearl[i])*.8,c[3]*.7,c[4]*1.2]
 init=np.r_[C,0,0];fit=least_squares(err,init,bounds=(np.r_[C-[25,5,25],-8,-4],np.r_[C+[25,5,25],8,4]),max_nfev=300);a=fit.x
 old=np.r_[np.linalg.norm(project(P,init)[2:]-uv[2:],axis=1),np.linalg.norm(project(F,init)[1]-magnolia[i])]
 new=np.r_[np.linalg.norm(project(P,a)[2:]-uv[2:],axis=1),np.linalg.norm(project(F,a)[1]-magnolia[i])]
 qu=Rotation.from_matrix(rot(a)).as_quat();height0=float(C[1]-gy(C[0],C[2]));height1=float(a[1]-gy(a[0],a[2]))
 assert height1>0 and height1<2.5
 poses[str(i)]={'cameraWorldM':a[:3].tolist(),'quatWXYZ':[float(qu[3]),*qu[:3].tolist()],'role':'public source registered with geometric controls only; appearance excluded from training','sourceIndex':i}
 fact={'sourceIndex':i,'originalEyeHeightAboveFittedGroundM':height0,'candidateEyeHeightAboveFittedGroundM':height1,'candidateHorizontalShiftM':float(np.linalg.norm((a[:3]-C)[[0,2]])),'candidatePitchYawDeg':a[3:5].tolist(),'geometricControls':5,'reserveLampCount':len(uv)-2,'reserveIncludesMagnoliaRoof':True,'oldReserveErrorPx512':old.tolist(),'newReserveErrorPx512':new.tolist(),'oldReserveMedianPx512':float(np.median(old)),'newReserveMedianPx512':float(np.median(new)),'oldLampControlErrorPx512':np.linalg.norm(project(P,init)[:2]-uv[:2],axis=1).tolist(),'newLampControlErrorPx512':np.linalg.norm(project(P,a)[:2]-uv[:2],axis=1).tolist(),'candidateCapErrorPx512':np.linalg.norm(project(B,a)[:2]-caps[i],axis=1).tolist()}
 rows.append(fact)
 im=Image.open(d/f'day-held-{i:02d}-ref.png').convert('RGB')
 for j,(name,c) in enumerate([('Original source',None),('Previous projection',init),('Recalibrated candidate',a)]):
  tile=im.copy();D=ImageDraw.Draw(tile)
  if c is not None:
   for k,(xy,t) in enumerate(zip(np.vstack([uv,caps[i],pearl[i],magnolia[i]]),np.vstack([project(P,c),project(B,c)[:2],project(F,c)]))):
    color='#4de0ef' if k in range(2,len(uv)) or k==len(uv)+3 else '#ffb641'
    D.line([tuple(xy),tuple(t)],fill=color,width=1);D.ellipse([xy[0]-2,xy[1]-2,xy[0]+2,xy[1]+2],outline='white',width=1);D.ellipse([t[0]-3,t[1]-3,t[0]+3,t[1]+3],outline=color,width=2)
  proof.paste(tile,(512*j,row*420));dr.text((512*j+5,row*420+389),f'View {i} | {name}',fill='white',font=font)
proof.save(out/'fixture-pose-1138-proof-private.jpg',quality=95)
(out/'poses-1138-private.json').write_text(json.dumps(poses,indent=2))
rep={'rows':rows,'controlDefinition':'Two measured lamp positions with estimated shade tops/caps and approximate Pearl antenna tip; remaining lamp heads and Magnolia roof reserved. Fixed focal lengths, bounded pitch/yaw and translation.','limits':'Reference annotations used only for camera geometry, not colors. Approximate shade/pier heights and far landmarks; calibration not surveyed. Prior camera heights ~4m inconsistent with ground-level public source images. Neither old nor new calibration is exact. Compare actual baseline/candidate at same corrected pose; report old-pose scores separately. Geometry controls are not independent appearance holdout points.'};(out/'fixture-pose-1138-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
