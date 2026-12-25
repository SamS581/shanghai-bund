"""Static measured roof/cornice/visible front feature triangulation for
Waldorf tower. Manual marks on native training-only crops; latest 278m
view reserved, no full-image holdout colors. Treat uncertain points as
diagnostic only."""
from pathlib import Path
import numpy as np,json
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/south-context-tower-914');M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']}
tracks={
'nearCornice':{160:[596,312],180:[605,305],199:[620,297],220:[632,289],244:[652,276],260:[674,267],278:[687,264]},
'farSideCornice':{160:[737,335],180:[747,326],199:[768,326],220:[780,319],244:[794,314],260:[805,311],278:[815,317]},
'nearMainRoof':{160:[596,243],180:[608,234],199:[620,222],220:[634,214],244:[650,203],260:[673,193],278:[686,183]},
'farSideMainRoof':{160:[733,267],180:[746,259],199:[765,252],220:[777,245],244:[791,239],260:[801,231],278:[812,234]},
'roofLogoCenter':{160:[535,251],180:[535,242],199:[542,235],220:[547,224],244:[551,203],260:[553,189],278:[560,181]},
'nearRoofPavilionTop':{160:[643,228],180:[649,220],199:[664,210],220:[680,203],244:[687,186],260:[696,181],278:[698,174]},
'frontBrightWindow':{160:[530,304],180:[536,300],199:[542,290],220:[548,284],244:[552,265],260:[559,250]},
'darkTowerTopCorner':{160:[450,150],180:[440,141],199:[430,130],220:[424,119],244:[385,100],260:[367,87],278:[350,71]},
}
def ray(k,uv):
 q=M[k];v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(uv)-np.array(q['imageSize'])/2)/q['focalPx'],1];return np.array(q['cameraWorldM']),v/np.linalg.norm(v)
def project(k,X):
 q=M[k];v=(X-np.array(q['cameraWorldM']))@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
rows={}
for name,tr in tracks.items():
 ks=[k for k in tr if k!=278];A=np.zeros((3,3));b=np.zeros(3)
 for k in ks:
  C,v=ray(k,tr[k]);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@C
 X=np.linalg.lstsq(A,b,rcond=None)[0];X=least_squares(lambda X:np.concatenate([project(k,X)-tr[k] for k in ks]),X,loss='soft_l1',f_scale=2).x
 error=[float(np.linalg.norm(project(k,X)-tr[k])) for k in ks];reserve=float(np.linalg.norm(project(278,X)-tr[278])) if 278 in tr else None
 rows[name]={'worldM':X.tolist(),'trainingMedianPx':float(np.median(error)),'trainingMaxPx':max(error),'reservedPx':reserve,'accepted':bool(np.median(error)<3.5 and max(error)<8 and reserve is not None and reserve<7 and -140<X[0]<-20 and 400<X[2]<550), 'trainingViews':ks}
 print(name,rows[name],flush=True)
(d/'roof-tracks-916-public.json').write_text(json.dumps({'tracks':rows,'limits':'Actual native source feature estimates. Reject tracks exceeding fit/reserve thresholds. Heights in route metric coordinates; not new survey height above ground.'},indent=2))
(d/'roof-observations-916-private.json').write_text(json.dumps(tracks,indent=2))
out=Image.new('RGB',(1728,1440),'#111111');g=ImageDraw.Draw(out)
for i,k in enumerate([160,199,220,244,260,278]):
 im=Image.open(d/f'view-{k}.jpg');dr=ImageDraw.Draw(im)
 for name,tr in tracks.items():
  if k not in tr:continue
  u=np.array(tr[k]);v=project(k,np.array(rows[name]['worldM']));dr.ellipse((u[0]-3,u[1]-3,u[0]+3,u[1]+3),outline='white',width=1);dr.ellipse((v[0]-4,v[1]-4,v[0]+4,v[1]+4),outline='lime' if rows[name]['accepted'] else 'red',width=2);dr.line((*u,*v),fill='white');dr.text((u[0]+3,u[1]-9),name,fill='white',stroke_width=1,stroke_fill='black')
 im=im.crop((120,35,900,560)).resize((576,390));x=i%3*576;y=i//3*720;out.paste(im,(x,y+30));g.text((x+5,y+5),str(k)+(' RESERVED' if k==278 else ' TRAIN'),fill='white')
out=out.crop((0,0,1728,1150));out.save(d/'roof-tracks-916-proof-private.jpg',quality=93)
