"""Train-only landmark triangulation for Shanghai Tower, SWFC and Jin Mao.
Measurements are approximate visual feature centers at original panorama
resolution. Roof centers/aperture positions may be viewpoint dependent."""
import json,numpy as np
from pathlib import Path
meta=json.load(open('three-towers-320/crop-records.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[]
for r in meta:
 q=poses[r['photoId']];assert q['role']=='train';rows.append((r,np.array(q['cameraLocalM']),np.array(q['rotationCameraToWorld'])))
# Manual measurements in native crop coordinates. Early Jin Mao spire is
# visibly occluded by SWFC, so it is explicitly omitted rather than guessed.
labels={'ShanghaiRoof':[[244,42],[255,43],[253,41],[260,42],[268,46],[274,45]],'ShanghaiDarkBelt':[[244,82],[253,83],[253,83],[259,85],[268,87],[274,88]],'SWFCroof':[[114,169],[126,172],[132,175],[145,183],[157,193],[169,201]],'SWFCAperture':[[112,192],[125,195],[130,201],[143,209],[155,219],[169,225]],'JinMaoTip':[None,None,[97,199],[105,207],[109,215],[109,220]]}
def ray(xy,row):
 r,C,Q=row;W,H=r['size'];x,y=np.asarray(xy)+np.asarray(r['crop'][:2])+.5;u=x/W*2*np.pi;lat=(.5-y/H)*np.pi;return np.array([np.sin(u)*np.cos(lat),np.sin(lat),-np.cos(u)*np.cos(lat)])@Q.T
def solve(C,V):
 A=np.eye(3)[None]-V[:,:,None]*V[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,C))
def proj(P,row):
 r,C,Q=row;W,H=r['size'];v=(P-C)@Q;n=np.linalg.norm(v);u=np.arctan2(v[0],-v[2])%(2*np.pi)*W/(2*np.pi)-.5;yy=(.5-np.arcsin(v[1]/n)/np.pi)*H-.5;return np.array([(u-r['crop'][0]+W/2)%W-W/2,yy-r['crop'][1]])
out={}
for name,pixels in labels.items():
 selected=[i for i,p in enumerate(pixels) if p is not None];C=np.array([rows[i][1] for i in selected]);V=np.array([ray(pixels[i],rows[i]) for i in selected]);P=solve(C,V);errors=[np.linalg.norm(proj(P,rows[i])-pixels[i]) for i in selected];loo=[]
 for j,i in enumerate(selected):
  keep=np.arange(len(C))!=j;pp=solve(C[keep],V[keep]);loo.append(np.linalg.norm(proj(pp,rows[i])-pixels[i]))
 out[name]={'worldM':P.tolist(),'trainingViews':len(selected),'fitMedianPixels':float(np.median(errors)),'leaveOneOutMedianPixels':float(np.median(loo)),'leaveOneOutMaxPixels':float(max(loo))}
(Path('three-towers-320')/'triangulated.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
