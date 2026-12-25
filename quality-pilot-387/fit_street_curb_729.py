"""Estimate lower road/near curb alignment from manually visible native-image
near roadside boundary traces. Fit shared mapped curb x/y corrections using
calibrated cameras and nearest projected curve. Reserve each complete
training source in turn. Curb identity is approximate where trees obscure it;
do not claim a surveyed lane-grade or all street geometry.
"""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/central-road-718');d=Path('quality-pilot-387/central-road-729');d.mkdir(exist_ok=True);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']};L=np.array(json.load(open('quality-pilot-387/central-road-728/mapped-cross-sections-728-private.json')))
# Roadside lower visible boundary at top of the near pedestrian apron. These
# are independent traces of a curve, not falsely identified same points.
obs={15:[(755,755),(815,761),(850,765)],40:[(765,777),(799,779),(878,785),(930,790)],60:[(686,779),(744,781),(920,791),(981,795)],80:[(714,760),(761,760),(879,755),(1005,748)]}
def P(a):
 return np.stack([L[:,2]+a[0],L[:,3]+a[1],L[:,0]],-1)
def proj(X,k):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];uv=(v[...,:2]/np.maximum(v[...,2:],1e-6)*K[:2]+K[2:])*1440;return uv,v[...,2]
def nearest(a,k,u):
 uv,dep=proj(P(a),k);A=uv[:-1];B=uv[1:];D=B-A;v=u-A;t=np.clip((v*D).sum(-1)/np.maximum((D*D).sum(-1),1e-6),0,1);x=A+t[:,None]*D;err=np.linalg.norm(x-u,axis=1);err[(dep[:-1]<5)|(dep[1:]<5)]=1e6;i=err.argmin();return float(err[i]),x[i],float(L[i,0]+t[i]*(L[i+1,0]-L[i,0]))
def err(a,ks):return np.array([nearest(a,k,np.array(u))[0] for k in ks for u in obs[k]])
def fit(ks):
 return least_squares(lambda a:np.r_[err(a,ks),.12*a[0],.3*a[1]],[3.,-1.],bounds=([-10,-4],[18,1.5]),loss='soft_l1',f_scale=4,max_nfev=150).x
base=err([0,0],list(obs));a=fit(list(obs));allerr=err(a,list(obs));loo=[]
for k in obs:
 b=fit([v for v in obs if v!=k]);r=err(b,[k]);loo.append({'source':k,'fitDxDy':b.tolist(),'oldMedianPx':float(np.median(err([0,0],[k]))),'reservedMedianPx':float(np.median(r))})
report={'nearEdgeShiftXZ_M':[float(a[0]),0.],'verticalShiftM':float(a[1]),'oldMedianPx':float(np.median(base)),'trainingMedianPx':float(np.median(allerr)),'leaveSourceOut':loo,'limits':'Approximate visible roadside boundary (may be sidewalk apron rather than carriageway curb). Image-space curve fit only; grade and width are weakly identifiable from these mostly parallel camera positions. Use as candidate test, not measured true lane geometry.'}
(d/'curb-alignment-729-private.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
out=Image.new('RGB',(1440,720),'#181818');dr=ImageDraw.Draw(out)
for j,k in enumerate(obs):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d0=ImageDraw.Draw(im)
 for col,b in [('yellow',[0,0]),('cyan',a)]:
  uv,dep=proj(P(b),k)
  for i in range(len(uv)-1):
   if min(dep[i],dep[i+1])>3 and np.linalg.norm(uv[i+1]-uv[i])<250:d0.line([tuple(uv[i]),tuple(uv[i+1])],fill=col,width=3)
 for u,v in obs[k]:
  d0.ellipse((u-3,v-3,u+3,v+3),outline='lime',width=2)
 out.paste(im.crop((0,650,1440,820)),(0,j*180+10));dr.text((12,j*180),f'Actual train {k}: old yellow / fit cyan / traced points green',fill='white')
out.save(d/'actual-curb-overlay-729-private.jpg',quality=95)
