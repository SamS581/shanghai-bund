"""Measure circular lantern canopy ring from visible static training-crop
outlines. Fit one horizontal ring's image extrema; approximate thickness,
not a scan. Use previously fitted roof axis as weak position prior."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
p=Path('quality-pilot-387/hsbc-dome-619');Q={int(q['key'].replace('view-','')):q for q in json.load(open(p/'manifest.json'))['sources']};roof=json.load(open(p/'dome-fit-620-private.json'))
# x-min, x-max, y-center of actual horizontal projecting canopy lip.
obs={110:(565,624,525),135:(567,632,521.5),160:(570,634,521),190:(566.4,629.6,524),220:(570,624,530),250:(573,620,537),280:(577,615,547)}
t=np.linspace(0,2*np.pi,180,endpoint=False)
def pred(a,z):
 x,c,y,r=a;P=np.stack([x+r*np.cos(t),np.full_like(t,y),c+r*np.sin(t)],axis=1);q=Q[z];C=np.array(q['cameraWorldM']);v=(P-C)@np.array(q['rotationWorldToCamera']).T;fx,fy,cx,cy=q['intrinsicsNormalized'];W,H=q['imageSize'];v=v[:,:2]/v[:,2:]*[W*fx,H*fy]+[W*cx,H*cy];return np.array([v[:,0].min(),v[:,0].max(),(v[:,1].min()+v[:,1].max())/2])
def err(a,K):return np.concatenate([*((pred(a,z)-obs[z]) for z in K),[(a[0]-roof['centerXZ'][0])/.8,(a[1]-roof['centerXZ'][1])/.8]])
a0=[*roof['centerXZ'],47.,3.]
bounds=([-59,179,43.7,1.5],[-50,190,50.5,5.])
a=least_squares(lambda a:err(a,list(obs)),a0,bounds=bounds,loss='soft_l1',f_scale=2,max_nfev=250).x;E=np.concatenate([pred(a,z)-obs[z] for z in obs]);loo=[]
for z in obs:
 K=[k for k in obs if k!=z];b=least_squares(lambda a:err(a,K),a,bounds=bounds,loss='soft_l1',f_scale=2,max_nfev=200).x;loo.extend(np.abs(pred(b,z)-obs[z]))
r={'centerXZ':a[:2].tolist(),'ringHeightM':float(a[2]),'ringRadiusM':float(a[3]),'medianErrorPx':float(np.median(np.abs(E))),'p90ErrorPx':float(np.percentile(np.abs(E),90)),'medianLeaveOneCameraOutPx':float(np.median(loo)),'observations':{str(z):x for z,x in obs.items()},'limits':'Manual projected horizontal ring extrema, actual calibrated source cameras; top/bottom column structure and ring thickness modeled from photo reference.'};(p/'lantern-ring-fit-621-private.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
