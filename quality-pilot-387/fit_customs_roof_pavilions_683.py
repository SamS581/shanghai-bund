"""Fit two visible Customs roof-corner pavilion cap silhouettes as upright
chamfered rectangles from native training photos. Actual cap extent and
height approximate; architectural moulding detail must be modeled."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/customs-front-661');m=json.load(open(p/'main-facade-663-report-private.json'));C=np.array(m['planeCenterXZ']);a=np.deg2rad(m['eastNormalAngleDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
# Upper cap extent left/right and topmost roof silhouette height, plus
# conservatively observed exterior lower rim (same camera).
obs={
'south':{20:[611,672,574,615],45:[581,655,549,596],120:[507,591,450,537],170:[560,657,504,580],195:[608,681,539,603],220:[616,691,567,628]},
'north':{20:[783,853,515,588],45:[803,900,475,555],120:[863,950,484,561],170:[769,841,565,613],195:[763,822,586,633],220:[744,811,604,652]}}
# Polygon chamfer fraction inferred from visible cap shape.
corners=np.array([[-1,-.7],[-.7,-1],[.7,-1],[1,-.7],[1,.7],[.7,1],[-.7,1],[-1,.7]])
def xyz(v,Y):
 e,n,re,rn,yt,yb=v;XZ=C+E*(e+corners[:,0]*re)[:,None]+N*(n+corners[:,1]*rn)[:,None];return np.column_stack([XZ[:,0],np.full(8,Y),XZ[:,1]])
def project(P,k):
 q=M[k];v=(P-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;K=q['intrinsicsNormalized'];return (v[:,:2]/v[:,2:]*K[:2]+K[2:])*np.array(q['imageSize'])
def pred(v,k):
 top=project(xyz(v,v[4]),k);bot=project(xyz(v,v[5]),k)
 return np.array([top[:,0].min(),top[:,0].max(),top[:,1].min(),np.median(bot[:,1])])
def err(v,kind,ks):return np.concatenate([pred(v,k)-np.array(obs[kind][k]) for k in ks])
def fit(kind,ks):
 n0=-16 if kind=='south' else 16
 lo=[-12,n0-7,1.2,1.2,31.,25.];hi=[3,n0+7,7.,7.,51.,41.];return least_squares(lambda v:err(v,kind,ks),[-3,n0,3.4,3.4,40.,33.],bounds=(lo,hi),loss='soft_l1',f_scale=4,max_nfev=500).x
rows={}
for kind in obs:
 x=fit(kind,list(obs[kind]));errs=err(x,kind,list(obs[kind]));loo=[]
 for k in obs[kind]:loo.extend(abs(err(fit(kind,[j for j in obs[kind] if j!=k]),kind,[k])))
 rows[kind]={'centerEAndN_M':x[:2].tolist(),'halfWidthsM':x[2:4].tolist(),'capTopY':float(x[4]),'lowerRimY':float(x[5]),'medianFitPx':float(np.median(abs(errs))),'medianLeaveOneOutPx':float(np.median(loo)),'p90LeaveOneOutPx':float(np.percentile(loo,90)),'parameters':x.tolist(),'observations':obs[kind]}
rep={'pavilions':rows,'limits':'Approximate visible cap silhouette bounds, chamfered rectangular assumption. Some golden background or adjoining tower obscures corners. No exact rear turret observations.'};(p/'roof-pavilions-683-private.json').write_text(json.dumps(rep,indent=2));print(rep)
o=Image.new('RGB',(1050,720),'#222');D=ImageDraw.Draw(o)
for i,k in enumerate(obs['south']):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);pts=[]
 for kind in rows:
  x=np.array(rows[kind]['parameters']);A=project(xyz(x,x[4]),k);B=project(xyz(x,x[5]),k);pts.extend(A.tolist()+B.tolist());d.line([tuple(q) for q in np.vstack([A,A[:1]])],fill='lime',width=2);d.line([tuple(q) for q in np.vstack([B,B[:1]])],fill='cyan',width=2)
 X=np.array(pts);crop=(int(X[:,0].min()-25),int(X[:,1].min()-25),int(X[:,0].max()+25),int(X[:,1].max()+25));im=im.crop(crop);im.thumbnail((350,340));xx=i%3*350;yy=i//3*360;o.paste(im,(xx,yy+20));D.text((xx+4,yy+3),f'Actual train {k}',fill='white')
o.save(p/'roof-pavilions-683-overlay-private.jpg',quality=94)
