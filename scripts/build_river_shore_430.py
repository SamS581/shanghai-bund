"""Physically occluding land on both actual OSM riverbanks, instead of
buildings floating in a rectangular water plane. Match same shared geometry
day, dusk, night. Material/terrain height approximate; no invented bank
continuation beyond the official polygon."""
import bpy,json,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';D=json.load(open(p/'shoreline-430/banks.json'));R=np.asarray(D['rows']);water=bpy.data.materials['rough Huangpu water'];road=bpy.data.materials.get('PBR roadway')
def mat(name,c,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes.get('Principled BSDF');n.inputs['Base Color'].default_value=(*c,1);n.inputs['Roughness'].default_value=rough;return m
if road is None:
 o=bpy.data.objects.get('continuous solid lower street context');road=o.data.materials[0] if o and len(o.data.materials) else mat('estimated inland terrain',(.12,.12,.11),.88)
east=mat('approximate Pudong hinterland ground',(.10,.11,.085),.90);walk=mat('estimated far riverfront concrete',(.25,.24,.20),.76);wall=mat('estimated river retaining concrete',(.19,.20,.17),.86)
def mesh(name,P,F,ma,UV=None):
 m=bpy.data.meshes.new(name);m.from_pydata([(x,-z,y) for x,y,z in P],[],F);m.update();o=bpy.data.objects.new(name,m);bpy.context.collection.objects.link(o);m.materials.append(ma)
 if UV is not None:
  u=m.uv_layers.new(name='UVMap');i=np.empty(len(m.loops),'i4');m.loops.foreach_get('vertex_index',i);u.data.foreach_set('uv',np.asarray(UV,'f4')[i].ravel())
 return o
def strip(name,L,C,yl,yr,ma):
 P=[];F=[];UV=[]
 for z,w,e,_ in R:
  for x,y in [(L(z,w,e),yl),(C(z,w,e),yr)]:P.append((x,y,z));UV.append((x/4,z/4))
  if len(P)>2:k=len(P)-4;F.append((k,k+2,k+3,k+1))
 return mesh(name,P,F,ma,UV)
# Wide physical river beneath actual land strips. Existing modeled waterfront
# and deck stay above this; shore strips terminate at exact available map ends.
old=bpy.data.objects.get('river')
if old:old.hide_render=True
mesh('extended physical Huangpu water',[(-1500,-5.55,-2500),(3500,-5.55,-2500),(3500,-5.55,3500),(-1500,-5.55,3500)],[(0,1,2,3)],water,[(0,0),(1,0),(1,1),(0,1)])
strip('mapped far east land actual bank',lambda z,w,e:e+12,lambda z,w,e:3500.,-3.36,-3.36,east)
strip('actual far east bank walk strip',lambda z,w,e:e,lambda z,w,e:e+12,-3.36,-3.36,walk)
strip('actual far east retaining shoreline',lambda z,w,e:e,lambda z,w,e:e,-5.55,-3.36,wall)
strip('actual west land underlying existing promenade',lambda z,w,e:-1500,lambda z,w,e:w,-4.35,-4.35,road)
strip('actual west retaining shoreline under deck',lambda z,w,e:w,lambda z,w,e:w,-5.55,-4.35,wall)
report={'riverBankRows':len(R),'mappedRangeZ':D['report']['mappedRangeZ'],'source':D['report']['source'],'priorBankMedianAbsoluteM':D['report']['priorBankMedianAbsoluteM'],'limits':'Shared OSM boundary geometry; physical ground level/material approximated, dock cutouts omitted, beyond polygon only neutral water context. Existing raised promenade deck unchanged.'};(p/'shoreline-430/scene-report.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-430-shore-candidate.blend'))
