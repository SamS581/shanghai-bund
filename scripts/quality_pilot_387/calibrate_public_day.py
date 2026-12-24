"""Calibrate newly acquired CC public day photos against independent triangulated
tower axes/heights from prior training captures. Pose is estimated; compare reserved
landmarks and use only if alignment is plausible. No user-owned camera data."""
import json,numpy as np,math
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageOps,ImageDraw
out=Path('quality-pilot-387/assets/day');m=json.load(open('release382/Full-scene/scene-manifest.json'));p=m['pearlLandmark']['axisXZ'];a=m['upperLandmarks']['axes']
W=np.array([[p[0],451.18372,p[1]],[p[0],275.05768,p[1]],[p[0],95.19465,p[1]],[a[0]['axisXZ'][0],a[0]['maxY'],a[0]['axisXZ'][1]],[a[1]['axisXZ'][0],a[1]['maxY'],a[1]['axisXZ'][1]],[a[2]['axisXZ'][0],a[2]['maxY'],a[2]['axisXZ'][1]]])
# Marks are on 1200-pixel wide source images, never heldout evaluation photographs.
cases=[('Pudong_Skyline_from_The_Bund_20260417.jpg',[[378,40],[372,210],[363,380],[760,151],[676,241]],770,[7,2,-220]),('Shanghai_skyline_Pudong.jpg',[[488,226],[480,385],[475,560],[788,331],[702,420]],800,[7,2,-220]),('Shanghai,_China_skyline.jpg',[[214,121],[213,308],[211,484],[878,139],[797,283],[748,306]],900,[58,2,220])]

def rot(v):
 yaw,pitch,roll=v;fw=np.array([math.cos(yaw)*math.cos(pitch),math.sin(pitch),math.sin(yaw)*math.cos(pitch)]);r=np.cross(fw,[0,1,0]);r/=np.linalg.norm(r);up=np.cross(r,fw);down=-up
 return np.stack([r*np.cos(roll)+down*np.sin(roll),-r*np.sin(roll)+down*np.cos(roll),fw])
def proj(q,W,H):
 C=q[:3];R=rot(q[3:6]);pc=(W-C)@R.T;f=q[6];return pc[:,:2]/pc[:,2,None]*f+np.array([600,H/2])
results=[]
for fn,marks,f0,c0 in cases:
 im=ImageOps.exif_transpose(Image.open(out/fn));H=im.height/im.width*1200;mark=np.array(marks,'f8')
 def fit(idx):
  def res(q):return np.r_[(proj(q,W[idx],H)-mark[idx]).ravel(),(q[6]-f0)/90.,(q[1]-2)/20.]
  best=None
  for z in [-350,-220,0,150,260]:
   q=[c0[0],c0[1],z,.08,.08,0,f0]
   r=least_squares(res,q,bounds=([-150,-20,-600,-.8,-.7,-.35,450],[250,100,450,.9,.7,.35,1600]),loss='soft_l1',f_scale=7,max_nfev=900)
   if best is None or r.cost<best.cost:best=r
  return best.x
 idx=np.arange(len(marks));q=fit(idx);Q=proj(q,W[idx],H);err=np.linalg.norm(Q-mark,axis=1);loo=[float(np.linalg.norm(proj(fit(idx[idx!=j]),W[j:j+1],H)[0]-mark[j])) for j in idx]
 info={'source':fn,'size':[im.width,im.height],'calibrationSize':[1200,H],'cameraWorldM':q[:3].tolist(),'rotationWorldToCamera':rot(q[3:6]).tolist(),'focalPxAt1200':q[6],'medianFitPx':float(np.median(err)),'medianLeaveOneOutPx':float(np.median(loo)),'fitErrorsPx':err.tolist(),'leaveOneOutPx':loo,'marks':marks,'projected':Q.tolist()}
 print(info,flush=True);results.append(info);im.thumbnail((1200,1000));d=ImageDraw.Draw(im)
 for j,((x,y),(u,v)) in enumerate(zip(mark,Q)):
  d.ellipse((u-5,v-5,u+5,v+5),outline='lime',width=2);d.line((x-6,y,x+6,y),fill='red',width=2);d.line((x,y-6,x,y+6),fill='red',width=2);d.text((u+5,v+5),str(j),fill='white')
 im.save(out/(fn.replace('.jpg','-fit.jpg')),quality=95)
(out/'calibration-report.json').write_text(json.dumps({'sources':results,'limits':'5–6 approximate landmark center marks at 1200px; camera focal and pose bounded; leave-one-landmark-out not full-photo holdout. No private photographs used.'},indent=2))
