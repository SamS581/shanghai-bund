"""Photo-triangulate actual SWFC aperture corner features. Same six
training frames as CP320; no evaluation photo used. The opening is treated
as a planar trapezoid with approximate extruded depth."""
import json,numpy as np
from pathlib import Path
meta=json.load(open('three-towers-320/crop-records.json'));poses={q['id']:q for q in json.load(open('capture/poses.json'))['poses']};rows=[]
for r in meta:
 q=poses[r['photoId']];assert q['role']=='train';rows.append((r,np.array(q['cameraLocalM']),np.array(q['rotationCameraToWorld'])))
# Native crop coordinates, manually measured inside front rim. Apparent
# corners differ slightly with view due to depth; LOO checks expose that.
xy=np.array([[[97,181],[129,180],[126,201],[102,202]],[[111,185],[143,184],[139,205],[116,207]],[[115,191],[149,187],[143,207],[121,211]],[[123,203],[160,199],[155,218],[130,221]],[[140,210],[174,205],[170,226],[146,228]],[[153,220],[185,213],[179,233],[159,238]]],dtype=float)
def ray(p,row):
 r,C,Q=row;W,H=r['size'];x,y=p+np.array(r['crop'][:2])+.5;u=x/W*2*np.pi;lat=(.5-y/H)*np.pi;return np.array([np.sin(u)*np.cos(lat),np.sin(lat),-np.cos(u)*np.cos(lat)])@Q.T
def solve(C,V):
 A=np.eye(3)[None]-V[:,:,None]*V[:,None,:];return np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,C))
def proj(P,row):
 r,C,Q=row;W,H=r['size'];v=(P-C)@Q;n=np.linalg.norm(v);u=np.arctan2(v[0],-v[2])%(2*np.pi)*W/(2*np.pi)-.5;y=(.5-np.arcsin(v[1]/n)/np.pi)*H-.5;return np.array([(u-r['crop'][0]+W/2)%W-W/2,y-r['crop'][1]])
C=np.array([r[1] for r in rows]);raw=[];report=[]
for j,name in enumerate(['topLeft','topRight','bottomRight','bottomLeft']):
 R=np.array([ray(p,r) for p,r in zip(xy[:,j],rows)]);p=solve(C,R);err=[np.linalg.norm(proj(p,r)-q) for r,q in zip(rows,xy[:,j])];loo=[]
 for i in range(len(C)):
  keep=np.arange(len(C))!=i;pp=solve(C[keep],R[keep]);loo.append(np.linalg.norm(proj(pp,rows[i])-xy[i,j]))
 raw.append(p);report.append({'corner':name,'worldM':p.tolist(),'medianFitPx':float(np.median(err)),'medianLeaveOneOutPx':float(np.median(loo))})
P=np.array(raw)
# Fit plane restricted to vertical y, horizontal width tangent from averaged
# left/right world differences. Constrain both top and bottom to level.
t=(P[1]-P[0]+P[2]-P[3])[[0,2]];t/=np.linalg.norm(t);norm=np.array([-t[1],t[0]])
if norm[0]<0:norm=-norm
center=P[:,[0,2]].mean(0);tt=(P[:,[0,2]]-center)@t;topY=P[:2,1].mean();botY=P[2:,1].mean();topCenter=tt[:2].mean();botCenter=tt[2:].mean();topWidth=abs(tt[1]-tt[0]);botWidth=abs(tt[2]-tt[3])
F=np.array([[topCenter-topWidth/2,topY],[topCenter+topWidth/2,topY],[botCenter+botWidth/2,botY],[botCenter-botWidth/2,botY]])
world=np.column_stack([center[0]+F[:,0]*t[0],F[:,1],center[1]+F[:,0]*t[1]])
err=[np.linalg.norm(proj(world[j],r)-xy[i,j]) for i,r in enumerate(rows) for j in range(4)]
rep={'rawCorners':report,'planarCornersM':world.tolist(),'centerXZ':center.tolist(),'tangentXZ':t.tolist(),'outwardDepthXZ':norm.tolist(),'topY':float(topY),'bottomY':float(botY),'topWidthM':float(topWidth),'bottomWidthM':float(botWidth),'heightM':float(topY-botY),'planarMedianFitPx':float(np.median(err)),'limits':'Approximate front rim corners, apparent feature centers depend on viewing angle. Vertical plane and level edges imposed; true backside geometry not surveyed. No holdout labels used.'}
(Path('swfc-aperture-325')/'aperture.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
