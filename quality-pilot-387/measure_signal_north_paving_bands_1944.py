"""Source-only manual dark transverse pavement band traces projected into actual raised path.
Use several calibrated dusk training panoramas, excluding local reserve57. No new geometry.
Existing surface alignment and manual pixel ambiguity are explicit; select only matching bands.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-pavement-audit-1943';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');W,H,F=1400,1000,720.;f=np.array([-.27,.025,-.962]);f/=np.linalg.norm(f);r=np.cross(f,[0,1.,0]);r/=np.linalg.norm(r);u=np.cross(r,f)
# Approximate band center-line visible portions only, not people. Image rows at native
# 1400x1000 training projections from cross-time registration; reserve row57 excluded.
marks={
 50:[[(65,775),(220,760),(340,749),(600,723)],[(365,902),(465,888),(630,870)],[(145,641),(235,630)]],
 56:[[(40,818),(265,801),(532,780),(635,768)],[(255,985),(464,954),(605,935)],[(235,693),(311,684)]],
 62:[[(284,750),(394,739),(485,731),(652,717)],[(190,889),(355,862),(484,840),(755,814),(827,806)],[(317,647),(383,637),(462,633)]]}
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];inv=ob.matrix_world.inverted();A=np.array([185.,500.]);t=np.array([.57,.82]);t/=np.linalg.norm(t);n=np.array([-.82,.57]);n/=np.linalg.norm(n)
def w(p):return Vector((p[0],-p[2],p[1]))
def ray(i,p):
 v=f+(p[0]-(W-1)/2)*r/F-(p[1]-(H-1)/2)*u/F;v/=np.linalg.norm(v);C=D['C'][i];hit,x,no,ix=ob.ray_cast(inv@w(C),inv.to_3x3()@w(v),distance=100)
 if not hit:return None
 q=ob.matrix_world@x;XZ=np.array([q.x,-q.y]);z=(XZ-A)@t;a=(XZ-A)@n
 return [float(a),float(z),float(q.z),XZ.tolist()]
rows=[]
for i,M in marks.items():
 for j,line in enumerate(M):
  P=[ray(i,q)for q in line];P=[p for p in P if p is not None]
  if len(P)<2:continue
  X=np.array([[q[0],q[1]]for q in P]);slope,offset=np.polyfit(X[:,0],X[:,1],1);err=np.abs(X[:,1]-(slope*X[:,0]+offset));rows.append({'row':i,'bandIndex':j,'points':len(P),'crossSpanM':float(np.ptp(X[:,0])),'southInterceptM':float(offset),'slopeSouthPerAcross':float(slope),'medianResidualM':float(np.median(err)),'worldPoints':P})
rows.sort(key=lambda q:q['southInterceptM']);groups=[]
for q in rows:
 if q['crossSpanM']<1.4 or abs(q['slopeSouthPerAcross'])>.6:continue
 if not groups or abs(q['southInterceptM']-np.median([p['southInterceptM']for p in groups[-1]]))>1.0:groups.append([q])
 else:groups[-1].append(q)
selected=[]
for g in groups:
 views=sorted({q['row']for q in g})
 if len(views)<2:continue
 X=np.array([[a[0],a[1]]for q in g for a in q['worldPoints']]);slope,offset=np.polyfit(X[:,0],X[:,1],1);err=np.abs(X[:,1]-(slope*X[:,0]+offset))
 if np.median(err)<.50 and np.ptp(X[:,0])>=2.0:selected.append({'trainingRows':views,'points':len(X),'southInterceptM':float(offset),'slopeSouthPerAcross':float(slope),'medianResidualM':float(np.median(err)),'widthApproxM':.78})
rep={'limits':'Approximate manual centrelines from training photo dark bands projected onto existing actual upper-path mesh. Not surveyed grout or physical width; projection depends on existing deck geometry. Only cross-view agreeing bands selected; no local reserve57 fit.','originXZ':A.tolist(),'alongXZ':t.tolist(),'acrossXZ':n.tolist(),'rows':rows,'bandsCorroborated':selected}
(O/'north-paving-band-fit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
