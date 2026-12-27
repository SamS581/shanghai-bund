"""Conservative source-density anonymous crowd in the previously empty northern
walk section. Counts are coarse lower bounds from training photograph deck strips,
not individual locations/trajectories. Prioritize a clear 6.4m capture-center strip."""
import numpy as np,json
from pathlib import Path
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-north-crowd-1953';A=json.load(open(O/'north-crowd-space-public.json'));G=json.load(open(J/'signal-north-vendor-fixtures-1954/blue-cart-rear-plane-public.json'));D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'][:,[0,2]]
origin=np.array([185.,500.]);t=np.array([.5707710618,.8211092467]);n=np.array([-.8211092467,.5707710618]);p=D-origin;sta=p@t;at=p@n;ii=np.argsort(sta);sta=sta[ii];at=at[ii]
# Source projected bands from rows56/59/62. Count ranges are conservative clearly-visible
# heads/standing figures, many hidden. They support more figures than current 0-1.
obs=[{'row':56,'qBands':{'-38:-29':[10,19],'-29:-20':[10,18],'-20:-12':[8,14]}},{'row':59,'qBands':{'-38:-29':[10,18],'-29:-20':[9,17],'-20:-12':[8,14]}},{'row':62,'qBands':{'-38:-29':[8,16],'-29:-20':[9,16],'-20:-12':[7,13]}}]
bands=[(-38,-29,9),(-29,-20,10),(-20,-12,8)];support=np.array([[q,d,y] for q,d,y,name,ok in A['samples'] if ok]);existing=np.array([x['worldXZ'] for x in A['existingActors']]);cart=np.array(G['rearAnchorXZ']);ct=np.array(G['southAlongXZ']);cn=np.array(G['acrossLeftXZ']);rng=np.random.default_rng(1955);plans=[]
def safe(q,d):
 P=origin+q*t+d*n;center=np.interp(q,sta,at)
 # continuous local strip, edge margin and previously checked support.
 if abs(d-center)<3.2:return False
 cc=P-cart;u=cc@ct;v=cc@cn
 if np.hypot(max(u,-G['inferredLengthM']-u,0),max(abs(v)-G['visibleRearWidthM']/2,0))<.8:return False
 if len(existing) and np.min(np.linalg.norm(existing-P,axis=1))<1.2:return False
 if any(np.linalg.norm(P-np.array(x['worldXZ']))<1.1 for x in plans):return False
 if np.min(np.linalg.norm(D-P,axis=1))<2.7:return False
 return True
for lo,hi,k in bands:
 for j in range(k):
  b=support[(support[:,0]>=lo+.2)&(support[:,0]<=hi-.2)]
  if not len(b):continue
  for z in range(250):
   ss=b[int(rng.integers(len(b)))];q=float(ss[0]+rng.uniform(-.52,.52));d=float(ss[1]+rng.uniform(-.19,.19));center=float(np.interp(q,sta,at))
   # prefer landward verge and riverside edge, not directly at unsupported rail.
   if d>center and d<-.2 and rng.random()<.25:continue
   if not safe(q,d):continue
   P=origin+q*t+d*n;heading=float(np.arctan2(t[0],t[1])+ (np.pi if rng.random()<.52 else 0)+rng.uniform(-.52,.52))
   if d<center and rng.random()<.42:heading=float(np.arctan2(-n[0],-n[1])+rng.uniform(-.45,.45))
   plans.append({'q':q,'across':d,'worldXZ':P.tolist(),'side':'river' if d<center else 'inland','headingRad':heading,'scale':float(rng.uniform(.90,1.08)),'centerClearanceM':abs(d-center)})
   break
out={'limits':'Coarse training source visual density by projected ten-metre deck strips, anonymous static population. Do not reproduce specific individuals or positions. Keep 6.4m interior center strip and exact ground/fixture checks at placement; actual crowd simulated later.','sourceCounts':obs,'targetBands':bands,'cameraStripWidthM':6.4,'plans':plans,'plannedCount':len(plans),'countsByBand':{str(a):sum(a<=p['q']<b for p in plans)for a,b,k in bands}}
(O/'north-crowd-density-plan-public.json').write_text(json.dumps(out,indent=2));print('planned',len(plans),'by band',out['countsByBand'])
