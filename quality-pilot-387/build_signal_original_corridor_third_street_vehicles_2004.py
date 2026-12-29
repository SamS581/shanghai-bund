"""Optional anonymous street scenery, on bounded existing source-visible
ground surfaces only. Vehicle locations, lane directions and timing are
synthetic, silhouettes approximate training-view traffic. No operational
vehicle simulation or reproduction of individual license plates."""
import bpy,numpy as np,runpy
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387'
def build(illuminated=True):
 D=np.load(R/'original-corridor-third-west-street-marked-appearance-hits-private.npz');P=D['world'];N=D['name'];s=bpy.context.scene;bpy.context.view_layer.update();dep=bpy.context.evaluated_depsgraph_get();M=runpy.run_path(str(root/'build_signal_original_corridor_third_street_vehicle_mesh_2004.py'));prototypes=[];used=[]
 if len(P)<120:return dict(placed=0,limits='Too little source-visible approximate street area; no inferred traffic placed.')
 # Two lanes on a physically supported existing road patch. The direction is
 # approximate and static rather than an operational traffic route.
 for name in sorted(set(N),key=lambda k:-int((N==k).sum())):
  q=P[N==name]
  if len(q)<120 or not any(k in name.lower()for k in ('road','street','asphalt','terrain')):continue
  A=q[:,:2]-np.median(q[:,:2],0);_,_,vv=np.linalg.svd(A,full_matrices=False);t=vv[0]
  if abs(t[1])<.70:t=np.array([0.,1.])
  if t[1]<0:t=-t
  u=np.array([-t[1],t[0]]);o=np.median(q[:,:2],0);l=(q[:,:2]-o)@t;w=(q[:,:2]-o)@u;lo,hi=np.percentile(l,[7,93]);wl,wh=np.percentile(w,[10,90])
  if hi-lo<17 or wh-wl<5.0:continue
  lanes=[wl+.30*(wh-wl),wl+.70*(wh-wl)];rng=np.random.default_rng(1228)
  if not prototypes:prototypes=[M['car']('2004 inferred silver passenger sedan',(.32,.36,.39),False,illuminated),M['car']('2004 inferred white passenger crossover',(.64,.65,.64),True,illuminated),M['car']('2004 inferred dark passenger sedan',(.035,.045,.065),False,illuminated),M['bus']('2004 inferred generic urban bus',illuminated)]
  for j,lane in enumerate(lanes):
   pos=lo+3.2+2*j
   while pos<hi-3 and len(used)<12:
    busChoice=j==0 and len(used)==0 and hi-lo>29;idx=3 if busChoice else int(rng.integers(0,3));halfL=5.3 if busChoice else 2.5;halfW=1.35 if busChoice else 1.05
    mid=o+t*pos+u*lane;hits=[];good=True
    for dx,dy in ((0,0),(-halfL,-halfW),(-halfL,halfW),(halfL,-halfW),(halfL,halfW)):
     a=mid+t*dx+u*dy;ok,l0,n,ix,ob,ma=s.ray_cast(dep,Vector((a[0],a[1],float(np.median(q[:,2])+3))),Vector((0,0,-1)),distance=8)
     if not ok or ob.name!=name or n.z<.9:good=False;break
     hits.append(l0.z)
    if good and np.ptp(hits)<.20 and all(np.linalg.norm(mid-p)>halfL+k+1 for p,k in used):
     e=bpy.data.objects.new('2004 optional inferred traffic exterior',None);s.collection.objects.link(e);e.instance_type='COLLECTION';e.instance_collection=prototypes[idx];e.location=(mid[0],mid[1],float(np.median(hits)));e.rotation_euler.z=float(np.arctan2(t[1],t[0])+(np.pi if j else 0));used.append((mid,halfL))
    pos+=12.4 if busChoice else float(rng.uniform(6.7,10.2))
  if used:break
 bpy.context.view_layer.update();return dict(placed=len(used),uniqueVisualPrototypes=len(prototypes),limits='Optional modeled stationary traffic on physically verified source-visible approximate road, no actual license plates, precise positions or motion claimed.')
