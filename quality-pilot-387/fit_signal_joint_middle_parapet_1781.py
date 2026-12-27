"""Join two adjacent measured plinths with a smooth static world-space parapet.
Fit training edge observations on both sides; no reserve color or reserve annotation is optimized.
"""
from pathlib import Path
from scipy.optimize import least_squares
import json,numpy as np
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-south-parapet-views-1769';B=J/'signal-south-parapet-next-1773';O=J/'signal-middle-parapet-1780';a=json.load(open(O/'middle-wall-fit-public.json'));b=json.load(open(B/'next-wall-fit-public.json'));cams={q['row']:q for q in json.load(open(A/'parapet-camera-public.json'))['views']};cams.update({q['row']:q for q in json.load(open(B/'parapet-camera-public.json'))['views'] if q['row']>=81})
P0=np.asarray(a['firstAnchor']);P1=np.asarray(b['lineAnchorXYZ']);Z=np.linspace(P0[2],P1[2],7)
top={int(k):v for k,v in a['topMarks'].items()};top.update({int(k):v for k,v in b['trainTopMarks'].items()});base={int(k):v for k,v in a['baseMarks'].items()};base.update({int(k):v for k,v in b['trainBottomMarks'].items()})
def project(i,P):
 q=cams[i];c=np.array(q['C']);f=np.array(q['target'])-c;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);v=np.asarray(P)-c;z=v@f;return np.stack([(q['W']-1)/2+q['F']*(v@r)/z,(q['H']-1)/2-q['F']*(v@u)/z],-1)
def points(x,b=False):
 xx,yy,h=x.reshape(3,-1);return np.stack([xx,yy-h if b else yy,Z],1)
def ext(P):
 return np.vstack([P[0]-(P[1]-P[0]),P,P[-1]+(P[-1]-P[-2])])
def distance(m,p):
 m=np.asarray(m);e=np.diff(p,axis=0);d=m[:,None,:]-p[:-1];t=(d*e).sum(-1)/np.maximum((e*e).sum(-1),1e-8);t=np.clip(t,0,1);q=d-t[...,None]*e;dd=np.linalg.norm(q,axis=-1);ii=dd.argmin(1);return dd[np.arange(len(m)),ii]
def obj(x):
 P=points(x);Q=points(x,True);xx,yy,h=x.reshape(3,-1)
 return np.concatenate([distance(m,project(i,ext(P)))for i,m in top.items()]+[distance(m,project(i,ext(Q)))for i,m in base.items()]+[(P[0]-P0)[:2]*10,(P[-1]-P1)[:2]*10,np.diff(xx,2)*8,np.diff(yy,2)*14,np.diff(h,2)*15,(h-.96)*2])
x0=np.concatenate([np.linspace(P0[0],P1[0],7),np.linspace(P0[1],P1[1],7),np.full(7,.96)])
lo=np.concatenate([x0[:7]-2.5,x0[7:14]-1.0,np.full(7,.7)]);hi=np.concatenate([x0[:7]+2.5,x0[7:14]+1.0,np.full(7,1.25)])
sol=least_squares(obj,x0,bounds=(lo,hi),loss='soft_l1',f_scale=2,max_nfev=700).x;P=points(sol);Q=points(sol,True)
# Reserves only assessed after the training curve is frozen; raw and visibly projected lines retained.
out={'limits':'Bounded seven-node smooth conditional wall fit across independently triangulated plinths, using only pre-existing training edge marks. End extrapolation only used for fitting points beyond plinths, not selected geometry. Real curb and wall may not be perfectly straight.','trainRows':list(top),'reserveRows':[72,78,79,80,82,85,87],'wallTopXYZ':P.tolist(),'wallBaseXYZ':Q.tolist(),'trainResidualPx':{i:{'top':distance(m,project(i,ext(P))).tolist(),'base':distance(base[i],project(i,ext(Q))).tolist()}for i,m in top.items()},'lengthM':float(np.linalg.norm(np.diff(P,axis=0),axis=1).sum())}
(O/'joint-middle-wall-public.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
for i in list(top)+[78,79,80,82,85,87]:
 file=(A if i<81 else B)/f'source{i}-parapet-private.jpg';im=Image.open(file);d=ImageDraw.Draw(im)
 for p,col in [(P,'cyan'),(Q,'yellow')]:
  pix=project(i,p);d.line([tuple(x)for x in pix],fill=col,width=2)
 im.crop((0,500,1100,800)).save(O/f'joint-middle-wall-{i}-private.jpg')
