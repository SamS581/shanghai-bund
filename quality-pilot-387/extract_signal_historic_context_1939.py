"""Recover selected earlier exact physical landmark geometry from owner-verified 959 scene.
Append only landmark object data by ID; do not restore the huge full scene into the current route.
First report old groups and material images; export compact candidate collection without modifying current.
"""
import bpy,json,numpy as np,re
from pathlib import Path
from mathutils import Vector
P=Path.cwd()/'restore/historic959/quality-pilot-959-composed-WIP.blend'
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-recovered-historic-context-1939';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-night-calibrated-1934/night-manual-upperpath-public.json'));T={k:np.asarray(v['XYZ']) for k,v in R['landmarkTriangulation'].items()}
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(P),link=False)as(f,b):
 names=[n for n in f.objects if n.startswith('landmark ')or n=='solid north context 442978949']
 print('loading only landmark objects',len(names),flush=True);b.objects=names
col=bpy.data.collections.new('Recovered historical architecture from 959');bpy.context.scene.collection.children.link(col)
for o in b.objects:
 if o:col.objects.link(o)
bpy.context.view_layer.update()
def xyz(v):return np.array([float(v.x),float(v.z),float(-v.y)])
groups={}
for o in col.objects:
 if o.type!='MESH' or o.hide_render:continue
 key='442978949'if '442978949'in o.name else re.match(r'landmark (\d+)',o.name).group(1)if re.match(r'landmark (\d+)',o.name)else None
 if key is None:continue
 v=np.asarray([xyz(o.matrix_world@Vector(b))for b in o.bound_box]);g=groups.setdefault(key,{'objects':[],'points':[],'imageFiles':{}});g['objects'].append(o);g['points']+=v.tolist()
 for m in o.data.materials:
  if not m or not m.use_nodes:continue
  for n in m.node_tree.nodes:
   if n.type=='TEX_IMAGE'and n.image:
    im=n.image;g['imageFiles'][im.name]={'name':im.name,'packed':bool(im.packed_file),'validData':bool(im.has_data),'fileName':Path(im.filepath).name}
rep={'limits':'Exact 959 scene verified byte-for-byte prior to read; selected earlier landmark objects and material metadata only. Original hidden alternate geometries not selected. Coordinates need verify compatibility with current physical route.','allGroups':[]}
for key,g in groups.items():
 V=np.asarray(g['points']);lo=V.min(0);hi=V.max(0);top=V[V[:,1]>=hi[1]-.5].mean(0);dist={}
 for name,pt in T.items():
  outside=np.maximum(lo-pt,np.maximum(pt-hi,0));dist[name]=float(np.linalg.norm(outside))
 rep['allGroups'].append({'id':key,'objectCount':len(g['objects']),'faces':sum(len(o.data.polygons)for o in g['objects']),'minXYZ':lo.tolist(),'maxXYZ':hi.tolist(),'upperBoundsCentreXYZ':top.tolist(),'distanceOutsideGroupBounds':dist,'packedImageCount':sum(x['packed']for x in g['imageFiles'].values()),'unpackedImages':[x for x in g['imageFiles'].values()if not x['packed']]})
for name in T:
 q=sorted(rep['allGroups'],key=lambda k:k['distanceOutsideGroupBounds'][name])[:5];print(name,[(x['id'],x['distanceOutsideGroupBounds'][name],x['maxXYZ'][1])for x in q],flush=True)
# Exact two known landmarks from earlier 959, far rectangle if compatible, and nearest verified
# other historic group remains selected only after visual/bounds validation.
(O/'recovered-context-audit-public.json').write_text(json.dumps(rep,indent=2))
