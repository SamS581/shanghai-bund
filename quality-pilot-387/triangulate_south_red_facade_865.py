"""Manual architectural correspondence fallback after SIFT tracks too
sparse. Match visible gable apexes and two bright second-level windows in
five source training crops, reserve last source camera. Robust multi-view
ray fit; candidate identity and map alignment still need verification."""
import numpy as np,json
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/south-plaza-structure-856');d=Path('quality-pilot-387/south-red-facade-864');M={q['key']:q for q in json.load(open(p/'manifest-private.json'))['sources']}
obs={
 'leftGableApex':{'view-175':[608,297],'view-183':[533,285],'view-191':[425,270],'view-199':[268,265],'view-207':[133,262]},
 'rightGableApex':{'view-175':[716,297],'view-183':[662,286],'view-191':[559,266],'view-199':[415,258],'view-207':[300,259]},
 'leftLowerBrightWindow':{'view-175':[617,363],'view-183':[546,354],'view-191':[431,345],'view-199':[284,346],'view-207':[128,354]},
 'rightLowerBrightWindow':{'view-175':[718,364],'view-183':[653,354],'view-191':[550,345],'view-199':[419,346],'view-207':[292,354]}
}
def ray(k,uv):
 q=M[k];v=np.r_[(np.array(uv)-np.array(q['imageSize'])/2)/q['focalPx'],1];v=np.array(q['rotationWorldToCamera']).T@v;return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def project(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.asarray(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
res={}
for name,track in obs.items():
 keys=list(track)[:-1];A=np.zeros((3,3));B=np.zeros(3)
 for k in keys:
  C,v=ray(k,track[k]);P=np.eye(3)-np.outer(v,v);A+=P;B+=P@C
 x=np.linalg.lstsq(A,B,rcond=None)[0]
 def err(X):return np.concatenate([project(k,X)-track[k] for k in keys])
 f=least_squares(err,x,loss='soft_l1',f_scale=2.5,max_nfev=200).x
 errs={k:float(np.linalg.norm(project(k,f)-v)) for k,v in track.items()}
 res[name]={'worldM':f.tolist(),'trainingMedianPx':float(np.median([errs[k] for k in keys])),'reservedPx':errs['view-207'],'errorsPx':errs,'accepted':float(np.median([errs[k] for k in keys]))<4 and errs['view-207']<9}
print(json.dumps(res,indent=2));left=np.array(res['leftLowerBrightWindow']['worldM']);right=np.array(res['rightLowerBrightWindow']['worldM']);t=right[[0,2]]-left[[0,2]];width=float(np.linalg.norm(t));t/=width;n=np.array([-t[1],t[0]]);n*=np.sign(n[0]);center=(left[[0,2]]+right[[0,2]])/2
report={'tracks':res,'lowerWindowPlaneCenterXZ':center.tolist(),'eastNormalXZ':n.tolist(),'alongAxisXZ':t.tolist(),'horizontalDistanceBetweenWindowCentersM':width,'accepted':all(v['accepted'] for v in res.values()),'limits':'Approximate manual identified architectural controls; if tracking ambiguous or reserved errors high, reject or refit from unambiguous exact features. No holdout texture. Gable peaks may lie behind facade plane; do not treat them as coplanar.'}
(d/'manual-865-public.json').write_text(json.dumps(report,indent=2));print(report)
panel=Image.new('RGB',(1000,1000),(20,20,20));dr=ImageDraw.Draw(panel)
for i,k in enumerate(obs['leftGableApex']):
 im=Image.open(p/(k+'.jpg'));D=ImageDraw.Draw(im)
 for name,track in obs.items():
  a=np.array(track[k]);b=project(k,np.array(res[name]['worldM']));D.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline='white',width=2);D.ellipse((b[0]-3,b[1]-3,b[0]+3,b[1]+3),outline='lime' if k!='view-207' else 'magenta',width=2);D.line([tuple(a),tuple(b)],fill='yellow')
 a=np.array([tr[k] for tr in obs.values()]);lo=a.min(0)-25;hi=a.max(0)+25;im=im.crop((*lo,*hi));im.thumbnail((480,280));x=i%2*500;y=i//2*330;panel.paste(im,(x+8,y+30));dr.text((x+8,y+10),k,fill='white')
panel.save(d/'manual-865-proof-private.jpg',quality=94)
