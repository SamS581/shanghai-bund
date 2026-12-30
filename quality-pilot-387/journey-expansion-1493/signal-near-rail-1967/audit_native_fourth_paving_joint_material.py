"""Read-only audit exact fourth-region physical paving joint material/UV.
No scene mutation, no rendering, no material fit."""
import bpy,json,numpy as np
from pathlib import Path
P=Path.cwd();R=P/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene
assert 'integrated-static-cache' in bpy.data.filepath and '-dusk-' in bpy.data.filepath
O=bpy.data.objects['2004 fourth corridor corridor refined upper promenade paving'];assert O.type=='MESH' and not O.hide_render
D=json.load(open(R/'original-corridor-fourth-refined-deck-private.json'));V=np.asarray(D['vertices']);assert len(V)==len(O.data.vertices);v=np.array([tuple(O.matrix_world@x.co)for x in O.data.vertices]);error=np.linalg.norm(v-V,axis=1);assert error.max()<.005
st=np.linspace(D['stationStart'],D['stationEnd'],len(v)//31);rows=np.where((st>=260)&(st<=278))[0];assert len(rows)>20
def val(a):
 if isinstance(a,(str,int,float,bool))or a is None:return a
 try:return [float(x)for x in a]
 except:return str(a)
def node(n):
 q=dict(name=n.name,type=n.type,bl_idname=n.bl_idname,inputs=[])
 for a in n.inputs:
  ins=dict(index=list(n.inputs).index(a),name=a.name,linked=a.is_linked,links=[dict(node=l.from_node.name,socket=l.from_socket.name)for l in a.links])
  if hasattr(a,'default_value'):
   try:ins['default']=val(a.default_value)
   except:pass
  q['inputs'].append(ins)
 for k in ('operation','vector_type','blend_type','interpolation','extension','projection','noise_dimensions','voronoi_dimensions','distance','feature','mapping','brick_offset','offset','offset_frequency','squash','squash_frequency','wave_type','bands_direction','rings_direction','wave_profile','uv_map','space','attribute_name'):
  if hasattr(n,k):
   try:q[k]=val(getattr(n,k))
   except:pass
 if getattr(n,'image',None):
  im=n.image;q['image']=dict(name=im.name,size=list(im.size),colorspace=im.colorspace_settings.name,packed=bool(im.packed_file),source=im.source)
 return q
mats=[]
for m in O.data.materials:
 if not m:continue
 q=dict(name=m.name,useNodes=m.use_nodes,nodes=[node(n)for n in m.node_tree.nodes]if m.use_nodes else [])
 mats.append(q)
# UV included only for the local source patch and exact original mesh.
faces=[];active=O.data.uv_layers.active
for p in O.data.polygons:
 ids=list(p.vertices)
 if max(ids)//31<rows.min()-1 or min(ids)//31>rows.max()+1:continue
 uv=[[float(x)for x in active.data[l].uv]for l in p.loop_indices]if active else []
 faces.append(dict(index=p.index,vertices=ids,materialIndex=p.material_index,uv=uv))
frozen=json.load(open(P/'CP1371-ground-joint-lines-frozen-train-private.json'));source=[{k:v for k,v in q.items()if k!='observations'}for q in frozen['lines']if q['family']=='long'and q['qualified']]
out=dict(object=O.name,vertices=len(v),deckSourceVerticesEqualWithinM=float(error.max()),localStationRows=len(rows),activeUV=active.name if active else None,localFaces=faces,materials=mats,sourceLongJointFamilies=source,selectedBandBuildersOnlyColor=True,limits='Exact original native paving material and UV audit. No scene changes/render. Source observed joint widths/depth unmeasured. Actual current selected CP1309 band builders copy base material and add dark color masks, not joint normal changes.')
(P/'CP1372-native-fourth-paving-material-audit-private.json').write_text(json.dumps(out,indent=2));print('native paving',len(v),'patch faces',len(faces),'mesh discrepancy',error.max(),'materials',[(m['name'],len(m['nodes']))for m in mats],flush=True)
for m in mats:
 print(m['name'],[(n['name'],n['type']) for n in m['nodes']],flush=True)
