"""Measure actual HSBC dome top finial, pedestal and star center from eight
native calibrated perspective training crops. Shared upright axis and three
heights; preserve observed star geometry rather than truncated old pole."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387/hsbc-dome-619');D={int(a['key'].replace('view-','')):a for a in json.load(open(p/'manifest.json'))['sources']};ring=json.load(open(p/'lantern-ring-fit-621-private.json'))
O={80:{'star':[591.5,477],'pedestalTop':[592,510],'pedestalBottom':[592,531.5]},110:{'star':[595,456],'pedestalTop':[595,495],'pedestalBottom':[595,516]},135:{'star':[600,443.5],'pedestalTop':[600,484],'pedestalBottom':[600,510.5]},160:{'star':[602,443.5],'pedestalTop':[602,484],'pedestalBottom':[602,510]},190:{'star':[597.5,449.5],'pedestalTop':[597.5,489],'pedestalBottom':[597.5,512.5]},220:{'star':[597,465],'pedestalTop':[597,501],'pedestalBottom':[597,523]},250:{'star':[595.5,479],'pedestalTop':[595.5,512],'pedestalBottom':[595.5,531.5]},280:{'star':[596,495],'pedestalTop':[596,523.5],'pedestalBottom':[596,540.5]}}
K={'pedestalBottom':2,'pedestalTop':3,'star':4}
def pred(a,z,k):
 X=np.array([a[0],a[K[k]],a[1]]);q=D[z];v=np.array(q['rotationWorldToCamera'])@(X-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsicsNormalized'];w,h=q['imageSize'];return v[:2]/v[2]*[fx*w,fy*h]+[cx*w,cy*h]
def err(a,keys):
 return np.concatenate([*[pred(a,z,k)-u for z in keys for k,u in O[z].items()],[(a[0]-ring['centerXZ'][0])/.5,(a[1]-ring['centerXZ'][1])/.5]])
a0=[*ring['centerXZ'],47.0,49.5,54.]
bounds=([-59,179,45,47,50],[-50,190,50,54,59])
a=least_squares(lambda a:err(a,list(O)),a0,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=200).x;e=np.linalg.norm(err(a,list(O))[:-2].reshape(-1,2),axis=1);loo=[]
for z in O:
 b=least_squares(lambda a:err(a,[k for k in O if k!=z]),a,bounds=bounds,loss='soft_l1',f_scale=2.5,max_nfev=200).x;loo.extend(np.linalg.norm(err(b,[z])[:-2].reshape(-1,2),axis=1))
r={'centerXZ':a[:2].tolist(),'pedestalBottomY':float(a[2]),'pedestalTopY':float(a[3]),'starCenterY':float(a[4]),'medianFitPx':float(np.median(e)),'p90FitPx':float(np.percentile(e,90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'observations':O,'limits':'Actual star/pedestal center observations; solid finial and star dimensions modeled from photo outlines. Shared upright axis; none of the held-out photo pixels used for fitting.'};(p/'finial-fit-633-private.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='observations'},indent=2))
