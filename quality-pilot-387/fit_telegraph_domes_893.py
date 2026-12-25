"""Triangulate both observed highest dome finials from five calibrated
native training photographs; sixth reserved. Dome radius and setbacks
inferred from measured façade and visible source silhouette, not claimed
as dense roof survey."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
d=Path('quality-pilot-387/telegraph-front-889')
M={int(q['key'].split('-')[1]):q for q in json.load(open(d/'manifest-private.json'))['sources']};p=json.load(open(d/'plane-890-public.json'));C=np.array(p['frontPlaneCenterXZ']);E=np.array(p['eastNormalXZ']);T=np.array(p['alongAxisXZ'])
tracks={'leftHighFinial':{237:[477,232],251:[464,224],260:[455,220],269:[449,219],279:[443,218],289:[445,218]},'rightHighFinial':{237:[813,218],251:[811,218],260:[798,225],269:[778,232],279:[762,243],289:[741,249]}}
def proj(k,X):
 q=M[k];v=(X-q['cameraWorldM'])@np.array(q['rotationWorldToCamera']).T;return v[:2]/v[2]*q['focalPx']+np.array(q['imageSize'])/2
rows={}
for name,obs in tracks.items():
 A=np.zeros((3,3));b=np.zeros(3);train=[k for k in obs if k!=289]
 for k in train:
  q=M[k];cam=np.array(q['cameraWorldM']);v=np.array(q['rotationWorldToCamera']).T@np.r_[(np.array(obs[k])-np.array(q['imageSize'])/2)/q['focalPx'],1];v/=np.linalg.norm(v);Q=np.eye(3)-np.outer(v,v);A+=Q;b+=Q@cam
 X=least_squares(lambda X:np.concatenate([proj(k,X)-obs[k] for k in train]),np.linalg.solve(A,b),loss='soft_l1',f_scale=2).x
 err={k:float(np.linalg.norm(proj(k,X)-xy)) for k,xy in obs.items()};rows[name]={'worldM':X.tolist(),'facadeLocalEAlongHeightM':[float((X[[0,2]]-C)@E),float((X[[0,2]]-C)@T),float(X[1])],'trainingMedianPx':float(np.median([err[k] for k in train])),'reserveErrorPx':err[289],'maxTrainErrorPx':max(err[k] for k in train),'accepted':max(err[k] for k in train)<4 and err[289]<4,'errors':err}
rep={'tracks':rows,'reservedTrainingView':289,'limits':'Two independently matched high finial centers; actual dome width and axis not a dense roof reconstruction. Physical curved roofs inferred from measured points and source photos.'};(d/'domes-893-public.json').write_text(json.dumps(rep,indent=2));print(rep)
out=Image.new('RGB',(1440,600),'#111111');g=ImageDraw.Draw(out)
for i,k in enumerate([237,251,260,269,279,289]):
 im=Image.open(d/f'view-{k}.jpg');dd=ImageDraw.Draw(im)
 for name,obs in tracks.items():
  a=proj(k,np.array(rows[name]['worldM']));b=np.array(obs[k]);dd.ellipse((b[0]-3,b[1]-3,b[0]+3,b[1]+3),outline='white',width=2);dd.ellipse((a[0]-3,a[1]-3,a[0]+3,a[1]+3),outline='lime',width=2)
 im=im.crop((335,190,910,340)).resize((480,126));x=i%3*480;y=i//3*290;out.paste(im,(x,y+25));g.text((x+5,y+4),str(k)+(' RESERVED' if k==289 else ' TRAIN'),fill='white')
out.save(d/'domes-893-proof-private.jpg',quality=95)
