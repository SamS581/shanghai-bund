"""Audit and candidate-recalibrate six existing public daytime training
projector cameras independently of the public source reserve. The old
4 m rig-height assumption is inconsistent with the actual pedestrian views.
Use landmark geometry only, no color fit. Do not replace active shader
camera or its depth/ID maps until the corrected visibility/atlas is rebuilt.
"""
from pathlib import Path
import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104';o=p/'day-train-pose-1140';o.mkdir(exist_ok=True)
N=json.load(open(d/'indexed-graph-1104-private.json'))['nodes'];L={q['name']:q for q in json.load(open(p/'rail-lamp-anchors-497.json'))};H={q['lampAnchor']:q['height'] for q in json.load(open(p/'lamp-pier-493-scene-report.json'))['supportSizes']};scene=json.load(open('release382/Full-scene/scene-manifest.json'))
# Native source training images displayed at 512x384. First two lamp heads,
# nearest cap, and Magnolia top are controls. Third lamp head only reserved.
uv={0:[[486.6,147.5],[357.4,172.6],[307,181.8]],1:[[401.4,157],[302.4,173.6],[258.5,182.0]],2:[[369,156],[278.0,172.2],[233.3,180]],3:[[310.8,135],[213.5,172.2],[182.5,182]],4:[[336.5,131.2],[236,173.5],[200.0,184]],5:[[401.5,127.6],[281.6,179.3],[251.2,192.8]]}
caps={0:[490.8,202.7],1:[403.3,203],2:[371.4,200],3:[312.7,218.4],4:[339.5,220],5:[408.4,231.5]};mag={0:[330,157.4],1:[280.3,158.9],2:[257,156.8],3:[265.1,168.6],4:[287.9,168.4],5:[337,175.5]}
P=[];B=[]
for k in range(6,9):
 key=f'lamp pole.{k:03d}';a,b=np.array(L[key]['lo']),np.array(L[key]['hi']);P.append([(a[0]+b[0])/2,b[2]+.35,-(a[1]+b[1])/2]);B.append([P[-1][0],a[2]+H[key],P[-1][2]])
P=np.asarray(P);B=np.asarray(B);F=np.array([[711.3,316.6,-1289.3]])
def gy(x,z):
 a,b,c=scene['pavement']['planeYXZ'];g=a*x+b*z+c
 for q in scene['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);g=g*(1-t)+(a*x+b*z+c)*t
 return float(g)
rows=[];positions={};grid=Image.new('RGB',(1536,840),'#222');dr=ImageDraw.Draw(grid);font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',14)
for j,n in enumerate(N):
 name=n.get('image','')
 if not name.startswith('north-day-') or '-depth' in name or '-id' in name:continue
 k=int(name.split('-')[2].split('.')[0]);val=lambda q:q['inputs'][1]['default'];C=np.asarray(val(N[j-13]),'f4')[[0,2,1]]*[1,1,-1];R=np.asarray([val(N[j-t]) for t in (12,11,10)])[:,[0,2,1]]*[1,1,-1];fx,fy,cx,cy=np.array([val(N[j-7]),val(N[j-4]),val(N[j-6]),val(N[j-3])])*[512,384,512,384];K=np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]);U=np.array(uv[k])
 # Camera matrices read from actual shader graph; optical axes are already
 # normalized. Left multiplication corrects pitch/yaw in camera frame.
 def rot(c):return Rotation.from_euler('xy',c[3:],degrees=True).as_matrix()@R
 def proj(p,c):
  x=(p-c[:3])@rot(c).T@K.T;return x[:,:2]/x[:,2:]
 def err(c):return np.r_[(proj(P,c)[:2]-U[:2]).ravel(),(proj(B,c)[0]-caps[k]).ravel(),(proj(F,c)[0]-mag[k])*.8,c[3]*.7,c[4]*1.2]
 init=np.r_[C,0,0];fit=least_squares(err,init,bounds=(np.r_[C-[20,5,20],-8,-4],np.r_[C+[20,5,20],8,4]),max_nfev=300);a=fit.x
 old=float(np.linalg.norm(proj(P,init)[2]-U[2]));new=float(np.linalg.norm(proj(P,a)[2]-U[2]));h0=float(C[1]-gy(C[0],C[2]));h1=float(a[1]-gy(a[0],a[2]));qualified=bool(new<old and 0.7<h1<2.3)
 row={'sourceIndex':k,'previousEyeHeightM':h0,'candidateEyeHeightM':h1,'reserveThirdLampBeforePx512':old,'reserveThirdLampAfterPx512':new,'controlsMeanErrorPx512':float(np.linalg.norm(np.vstack([proj(P,a)[:2],proj(B,a)[:1],proj(F,a)])-np.vstack([U[:2],caps[k],mag[k]]),axis=1).mean()),'qualifiedCandidate':qualified}
 rows.append(row);positions[str(k)]={'C':a[:3].tolist(),'R':rot(a).tolist(),'Knormalized':[fx/512,fy/384,cx/512,cy/384],'qualifiedCandidate':qualified}
 im=Image.open(d/f'north-day-{k}.png-private.bin').convert('RGB').resize((512,384));D=ImageDraw.Draw(im)
 for q,t0,t1 in zip(np.vstack([U,caps[k],mag[k]]),np.vstack([proj(P,init),proj(B,init)[:1],proj(F,init)]),np.vstack([proj(P,a),proj(B,a)[:1],proj(F,a)])):
  D.line([tuple(q),tuple(t0)],fill='#ff9d44',width=1);D.line([tuple(q),tuple(t1)],fill='#4ddcef',width=2);D.ellipse([q[0]-2,q[1]-2,q[0]+2,q[1]+2],outline='white')
 x=k%3*512;y=k//3*420;grid.paste(im,(x,y));dr.text((x+3,y+389),f'Train {k}: {h0:.2f}→{h1:.2f}m; reserved lamp {old:.1f}→{new:.1f}px',fill='white',font=font)
assert len(rows)==6
grid.save(o/'source-pose-1140-proof-private.jpg',quality=94);(o/'source-poses-1140-private.json').write_text(json.dumps(positions,indent=2))
rep={'sourceCameras':len(rows),'rows':rows,'qualifiedCandidateCameras':sum(q['qualifiedCandidate'] for q in rows),'limits':'Public train source images only; approximate landmark and cap geometry, third lamp reserved for independent registration check. Candidate pose is not surveyed. Do not reuse old visibility maps or atlas after pose changes; regenerate full color alpha/depth/identity, verify source visibility and holdout renders before selecting.'};(o/'source-pose-1140-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
