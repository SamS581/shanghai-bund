from pathlib import Path
import sys,json,numpy as np
from scipy.optimize import least_squares
from PIL import Image,ImageDraw
O=Path(__file__).resolve().parent;sys.path.insert(0,str(O.parent/'signal-plaza-paving-bands-candidate'))
from sweep_surface import *
O=Path(__file__).resolve().parent
TAR=json.load(open(O/'bench-targets-private.json'));BF=1400
obs=json.load(open(O/'bench-observations-private.json'));old=json.load(open(O/'bench-fits-public.json'))
def proj(k,i,p):return projection(C[i],np.array(p),np.array(TAR[k]['target']),BF)
def points(p):
 s,t,Y,L,SS,wl,ws,ang=p;d=np.array([np.sin(ang),-np.cos(ang)]);e=np.array([np.cos(ang),np.sin(ang)]);a0=np.array([s,t])
 A=np.array([a0,a0+d*L,a0+e*SS,a0+d*ws+e*wl,a0+e*SS+d*ws,a0+d*L+e*wl])
 def q(x):zz=xz(x);return np.array([zz[0],Y,zz[1]])
 return A,np.array([q(x) for x in A])
out={}
for k,oo in obs.items():
 p0=np.array(old[k]['paramsS_T_SeatY_LongLength_ShortLength_LongWidth_ShortWidth_Angle']);s0,t0=p0[:2]
 # Fit placement and shape using measured endpoint pixels; constrain seat height to plausible contact with currently selected physical grade.
 # Corner widths are observed only for EF, base/arm minima copied only as an explicit soft regularization.
 p0[1]=max(-3.15,min(-2.38,p0[1]));p0[2]=np.clip(p0[2],grade(np.array([s0,-4]))+.38,grade(np.array([s0,-4]))+.58)
 def err(p,skip=None):
  A,q=points(p);e=[]
  for j,rows in oo.items():
   for i,xy in rows.items():
    if i==skip:continue
    w=.72 if k in ('CD','DE')and j=='1' else (0.45 if k=='EF' and int(j)>2 else 1.)
    e.extend((proj(k,int(i),q[int(j)])-xy)*w)
  ground=grade(A)
  # keep entire piece on or immediately tangent to the physical pad; small tolerance allows actual photo inferred border overlap.
  e.extend([max(0, float(-6.10-A[:,1].min()))*90,max(0,float(A[:,1].max()+2.20))*90])
  h=p[2]-ground
  e.extend([max(0,.32-float(h.min()))*100,max(0,float(h.max())-.65)*100])
  e.extend([(p[3]-3.516)*3,(p[4]-1.196)*3,(p[5]-.419)*15,(p[6]-.648)*15,p[7]*30])
  return e
 l=[s0-1.8,-3.3,-6.3,2.65,.72,.32,.46,-.14];h=[s0+1.8,-2.32,-5.15,3.98,1.75,.65,.85,.14]
 if k=='EF': h[2]=float(grade(np.array([s0,-4]))+.60)
 p0=np.clip(p0,np.array(l)+1e-5,np.array(h)-1e-5)
 p=least_squares(err,p0,bounds=(l,h),loss='soft_l1',f_scale=3).x;A,q=points(p)
 r={j:{i:float(np.linalg.norm(proj(k,int(i),q[int(j)])-xy))for i,xy in rows.items()}for j,rows in oo.items()}
 ids=sorted(set(i for rr in oo.values()for i in rr));loo={}
 for i in ids:
  pp=least_squares(lambda z:err(z,i),p,bounds=(l,h),loss='soft_l1',f_scale=3).x
  Aq,tq=points(pp)
  loo[i]=[float(np.linalg.norm(proj(k,int(i),tq[int(j)])-rows[i]))for j,rows in oo.items()if i in rows]
 med=float(np.median([x for a1 in r.values()for x in a1.values()])); lmed=float(np.median([x for a1 in loo.values()for x in a1]))
 print(k,p,med,lmed,'seatheight',p[2]-grade(A),'extent',A.min(0),A.max(0))
 out[k]={'parameters':p.tolist(),'cornerXYZ':q.tolist(),'cornerST':A.tolist(),'medianPx':med,'trainingLeaveOneCameraMedianPx':lmed,'trainingObservedResidualsPx':r,'trainingLeaveOneCameraResidualsPx':loo,'seatHeightRangeAboveGradeM':[float((p[2]-grade(A)).min()),float((p[2]-grade(A)).max())],'note':'Regularized source image corner fit, including physical support constraint; occupied hidden arms not directly observed.'}
 for i in TAR[k]['views']:
  im=Image.open(O/f'bench-{k}-{i}-source-private.jpg');dr=ImageDraw.Draw(im);pts=proj(k,i,q)
  dr.line([tuple(pts[j])for j in [0,1,5,3,4,2,0]],fill='lime',width=2)
  for j,(x,y)in enumerate(pts):dr.ellipse((x-3,y-3,x+3,y+3),outline='yellow',width=2);dr.text((x+4,y),str(j),fill='yellow')
  im.save(O/f'bench-{k}-{i}-refit-private.jpg')
(O/'bench-grade-fits-public.json').write_text(json.dumps(out,indent=2))
