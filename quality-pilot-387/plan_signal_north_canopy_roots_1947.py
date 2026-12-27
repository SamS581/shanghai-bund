"""Ground-screen near north canopy root positions from actual source-supported hull.
Conservative 55m interval; no extrapolation to unconstrained far hull boundary.
Existing raised walk protected; use actual terrain hits, reject road or structural roof.
"""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vegetation-1946';R=json.load(open(O/'canopy-hull-public.json'));I=json.load(open(O/'north-vegetation-inventory-public.json'));D=np.load(O/'canopy-hull-private.npz');local=D['local'];counts=D['hits'];A=np.array(R['originXZ']);t=np.array(R['alongXZ']);n=np.array(R['acrossXZ']);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get()
deck=bpy.data.objects['1656 upper path scoped to fitted landward edge'];terrain=bpy.data.objects['1656 continuous graded mapped terrain'];bpy.context.view_layer.update()
def w(p):return Vector((p[0],-p[2],p[1]))
def ray(ob,xz):
 iv=ob.matrix_world.inverted();ok,p,no,i=ob.ray_cast(iv@w([xz[0],14,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=50)
 if not ok:return None
 hit=ob.matrix_world@p;mat=ob.data.materials[ob.data.polygons[i].material_index].name if ob.type=='MESH'and i>=0 else ''
 return {'Y':float(hit.z),'material':mat,'object':ob.name}
R0=[]
for i,q in enumerate([-46,-38,-30,-22,-14,-6,2]):
 mask=(abs(local[:,0]-q)<3.5)&(local[:,1]>=5)&(local[:,1]<=19)&(local[:,2]>.5)&(counts>=3)
 P=local[mask]
 if len(P)<25:continue
 stats=np.percentile(P,[10,50,90],axis=0);plan={'stationQ':q,'sourceHullVoxels':len(P),'hullLocal10_50_90':stats.tolist(),'groundOptions':[],'selected':None}
 bound=min(I['upperPathSections'],key=lambda x:abs(x['southQ']-q));edge=bound['acrossMinMax'][1]
 # Source visual hull does not establish exact trunks. Candidate root closer to
 # planted strip, not the back of the silhouette cone; actual terrain checks.
 for d in np.arange(max(edge+1.8,5.4),min(15.75,stats[2,1]+1),.6):
  xz=A+q*t+d*n;up=ray(deck,xz);g=ray(terrain,xz)
  if up or not g:continue
  if any(k in g['material'].lower()for k in ('carriageway','river','water','road','vehicle','roadway','asphalt')):continue
  # reject solid building roofs/other objects via current scene ray.
  o=w([xz[0],14,xz[1]]);v=Vector((0,0,-1));top=None
  for j in range(8):
   ok,p,no,ix,obj,ma=s.ray_cast(dg,o,v,distance=50)
   if not ok:break
   if obj.hide_render:o=p+v*.02;continue
   top={'object':obj.name,'Y':float(p.z)};break
  if top and top['Y']>g['Y']+.55 and not any(k in top['object'].lower()for k in ('shrub','hedge','foliage','canopy','tree')):continue
  if top and top['Y']>g['Y']+3.0 and any(k in top['object'].lower()for k in ('tree','canopy','foliage')):continue
  plan['groundOptions'].append({'rootAcross':float(d),'xz':xz.tolist(),'ground':g,'topSurface':top,'clearanceFromRaisedWalkM':float(d-edge)})
 if plan['groundOptions']:
  desired=max(edge+2.4,float(stats[1,1])-.9);best=min(plan['groundOptions'],key=lambda a:abs(a['rootAcross']-desired));plan['selected']=best
 R0.append(plan)
rep={'limits':'Source-visual-hull constrained approximate tree root candidates; actual modeled terrain and raised-path clearance checks. No surveyed trunk locations or dense foliage reconstruction. Existing tall canopy collision candidates rejected.','originXZ':A.tolist(),'alongXZ':t.tolist(),'acrossXZ':n.tolist(),'plans':R0,'accepted':sum(x['selected']is not None for x in R0)}
(O/'north-canopy-root-plan-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
