"""Triangulate the actual Art Deco central crown and raised side piers from
native training images. Visible silhouette points, not complete roof geometry."""
import json,numpy as np
from pathlib import Path
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
p=Path('quality-pilot-387/trade-union-front-689');M={int(q['key'].split('view-')[1]):q for q in json.load(open(p/'manifest.json'))['sources']}
# Actual front crown stone tip vs flag tip distinguished. Top pier center
# approximated only where its front parapet is visible, not rear roof edges.
obs={'centralStoneTip':{-10:(756,587),15:(767,566),40:(777,553),60:(784,550),85:(776,565)},'flagPoleTop':{-10:(772,557),15:(779,533),40:(782,516),60:(782,516),85:(765,533)},'leftPierTop':{15:(673,653),40:(665,645),60:(650,638),85:(656,637)},'rightPierTop':{-10:(848,635),15:(880,623),40:(900,633),60:(900,638),85:(870,660)}}
def project(X,k):
 s=M[k];q=(X-np.array(s['cameraWorldM']))@np.array(s['rotationWorldToCamera']).T;K=s['intrinsicsNormalized'];return (q[:2]/q[2]*K[:2]+K[2:])*np.array(s['imageSize'])
def initial(k,v):
 s=M[k];C=np.array(s['cameraWorldM']);fx,fy,cx,cy=s['intrinsicsNormalized'];W,H=s['imageSize'];u,y=v;D=np.array([(u/W-cx)/fx,(y/H-cy)/fy,1])@np.array(s['rotationWorldToCamera']);D/=np.linalg.norm(D);return C,D
def fit(ks,obs1):
 A=np.zeros((3,3));b=np.zeros(3)
 for k in ks:
  C,D=initial(k,obs1[k]);Q=np.eye(3)-np.outer(D,D);A+=Q;b+=Q@C
 x=np.linalg.solve(A,b)
 return least_squares(lambda v:np.concatenate([project(v,k)-np.array(obs1[k]) for k in ks]),x,loss='soft_l1',f_scale=2,max_nfev=500).x
rows={}
for label,ob in obs.items():
 x=fit(list(ob),ob);errs=[float(np.linalg.norm(project(x,k)-ob[k])) for k in ob];loo=[float(np.linalg.norm(project(fit([j for j in ob if j!=k],ob),k)-ob[k])) for k in ob];rows[label]={'worldM':x.tolist(),'medianReprojectionPx':float(np.median(errs)),'medianLeaveOneOutPx':float(np.median(loo)),'observations':ob}
rep={'features':rows,'limits':'Manual silhouette feature association. Side pier centers less exact than flag/crown, roof behind front not measured.'};(p/'crown-691-private.json').write_text(json.dumps(rep,indent=2));print(rep)
o=Image.new('RGB',(1000,625),'#222');D=ImageDraw.Draw(o)
for j,k in enumerate([-10,15,40,60,85]):
 im=Image.open(p/f'view-{k}.jpg').convert('RGB');d=ImageDraw.Draw(im);pts=[]
 for lab,q in rows.items():
  if k not in obs[lab]:continue
  u=np.array(obs[lab][k]);v=project(np.array(q['worldM']),k);pts.extend([u,v]);d.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white');d.ellipse((v[0]-3,v[1]-3,v[0]+3,v[1]+3),outline='lime',width=2);d.line((*u,*v),fill='yellow')
 X=np.array(pts);b=(int(X[:,0].min()-50),int(X[:,1].min()-20),int(X[:,0].max()+50),int(X[:,1].max()+80));im=im.crop(b);im.thumbnail((330,285));xx=j%3*333;yy=j//3*310;o.paste(im,(xx,yy+20));D.text((xx+5,yy+3),f'Actual train {k}',fill='white')
o.save(p/'crown-691-overlay-private.jpg',quality=94)
