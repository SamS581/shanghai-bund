"""Find actual visible north night facade materials and world locations by calibrated render rays.
No scene changes. Only candidate material audit to explain white/black architecture.
"""
import bpy,numpy as np,json,collections
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-city-lighting-1927';R=json.load(open(O/'night-city-lighting-public.json'))
q=next(q for q in R['views']if q['label']=='north'and q['candidate']=='baseline');C=np.asarray(q['eyeXYZ']);f=np.asarray(q['direction']);f/=np.linalg.norm(f);r=np.cross(f,[0.,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);F=960*620/1050
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(p):return [float(p.x),float(p.z),float(-p.y)]
s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();hits=[]
for yy in range(210,335,7):
 for xx in range(165,370,7):
  ray=f+r*((xx-479.5)/F)+u*((299.5-yy)/F);d=w(ray).normalized();origin=w(C)
  for _ in range(8):
   ok,p,no,face,o,m=s.ray_cast(dg,origin,d,distance=1800.)
   if not ok:break
   if o.hide_render or all(c.hide_render for c in o.users_collection):origin=p+d*.015;continue
   if o.type=='MESH' and 0<=face<len(o.data.polygons):
    ix=o.data.polygons[face].material_index;mat=o.data.materials[ix] if ix<len(o.data.materials)else None
    hits.append({'pixel':[xx,yy],'XYZ':xyz(p),'object':o.name,'material':mat.name if mat else None})
   break
by=collections.Counter((x['object'],x['material'])for x in hits);print(by.most_common(20))
rep={'limits':'Actual render-visible scene ray audit from the already rendered northern walking-height camera. Source nearby north photos contain amber masonry; this only locates actual existing shaders, no absolute night photometry.','hits':len(hits),'grouped':[]}
for (o,m),count in by.most_common():
 if count<3:continue
 X=np.asarray([q['XYZ']for q in hits if q['object']==o and q['material']==m]);ma=bpy.data.materials.get(m)
 nodes=[]
 if ma and ma.use_nodes:
  for n in ma.node_tree.nodes:
   if n.type=='EMISSION':nodes.append({'name':n.name,'type':n.type,'strength':float(n.inputs['Strength'].default_value),'color':list(n.inputs['Color'].default_value),'colorLinked':n.inputs['Color'].is_linked})
   if n.type=='BSDF_PRINCIPLED':nodes.append({'name':n.name,'type':n.type,'emissionStrength':float(n.inputs['Emission Strength'].default_value),'emission':list(n.inputs['Emission Color'].default_value),'emissionColorLinked':n.inputs['Emission Color'].is_linked})
 rep['grouped'].append({'object':o,'material':m,'count':count,'medianXYZ':np.median(X,axis=0).tolist(),'minXYZ':X.min(0).tolist(),'maxXYZ':X.max(0).tolist(),'nodes':nodes})
(O/'north-architecture-material-audit-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
