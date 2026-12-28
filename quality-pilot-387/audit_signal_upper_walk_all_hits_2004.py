"""Ray through all render geometry at source route/deck points, without
assuming positive normals or object name-based ground. Check actual upper
path and potential back-facing surface normals before adding any geometry."""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';Q=np.load(R/'northern-upper-walk-source-support-private.npz');F,N,base=Q['F'],Q['N'],Q['base'];s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();out=[];cnt=collections.Counter()
for t in np.arange(-20,21,2):
 for n in (-3,0,3,6,9):
  x,z=base+t*F+n*N;loc=Vector((x,-z,2));hits=[]
  for _ in range(30):
   h,l,no,i,o,ma=s.ray_cast(deps,loc,Vector((0,0,-1)),distance=15)
   if not h:break
   mat=''
   if o.type=='MESH' and 0<=i<len(o.data.polygons):
    mi=o.data.polygons[i].material_index
    if mi<len(o.data.materials)and o.data.materials[mi]:mat=o.data.materials[mi].name
   hits.append({'object':o.name,'height':float(l.z),'normalZ':float(no.z),'material':mat,'hideRender':bool(o.hide_render)})
   if 'upper path' in o.name.lower():cnt['upperPathHits']+=1;cnt['positiveNormals']+=int(no.z>.65);cnt['nearSourceHeight']+=int(abs(l.z+2.8)<.4)
   loc=l+Vector((0,0,-.015))
  out.append({'along':float(t),'cross':float(n),'hits':hits})
(R/'northern-upper-walk-all-ray-hits-private.json').write_text(json.dumps(out,indent=2));print(cnt,flush=True);print([(r['along'],r['cross'],[(h['object'],round(h['height'],2),round(h['normalZ'],2))for h in r['hits'][:4]])for r in out if r['cross']==0],flush=True)
