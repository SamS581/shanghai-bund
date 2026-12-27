"""Transfer only selected physical south skyline objects to day/night modes.
Exact disconnected proxy removal in each mode, no dusk photo emission transfer.
Mode-specific lighting remains from original day/night scene. Actual paired camera tests.
"""
import bpy,numpy as np,json,time,runpy,bmesh,hashlib,os
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';O=J/'signal-south-physical-modes-1766';O.mkdir(exist_ok=True)
mode=os.environ.get('BUND_LIGHT_MODE','day');assert mode in ('day','night')
source=J/'signal-south-rooted-render-1765/signal-dusk-south-rooted-1765.blend'
names=['1738 Bund SOHO 1287050297 exact bounded replacement','1756 source constrained lower SOHO wing','1757 Huarong photograph constrained structure','1759 Oriental Hotel native geometry constrained exterior','1763 south rooted tree B branching','1763 south rooted tree B supported leaves','1763 south rooted tree A branching','1763 south rooted tree A supported leaves','1765 inferred narrow planted strip']
# Do not append photography emission objects; they encode dusk illumination.
rep={'limits':'Exactly the selected physical geometry from dusk; no dusk photographic emission transferred. Day/night stone and glass remain approximate physical appearance; no claim of independent photographic day/night colors. Proxy isolation verified separately in each mode.','mode':mode,'actualViews':[],'isolations':[]}
s=bpy.context.scene;c=s.camera;plan=json.load(open(A/'comparison-camera-plan.json'));crop=[430,0,890,270];ids=['1778329123243485','4152828981687626']
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
def look(q):
 c.location=w(q['camera_xyz']);c.rotation_euler=(w(q['target_xyz'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];c.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(lab):
 s.render.filepath=str(O/(mode+'-'+lab+'.png'));tt=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':lab,'seconds':time.time()-tt});(O/(mode+'-sync-public.json')).write_text(json.dumps(rep,indent=2))
for i in ids:look(plan[i]);render(i+'-baseline')
for script in [A/'isolate_proxy.py',J/'signal-soho-wing-1756/isolate_wing_proxy.py',J/'signal-south-huarong-1757/isolate_huarong_proxy.py']:
 r=runpy.run_path(str(script))['result'];assert r['status']=='unique exact disconnected proxy',(script,r['status']);p=bpy.data.objects[r['object']]
 if p.data.users>1:p.data=p.data.copy()
 bm=bmesh.new();bm.from_mesh(p.data);bm.faces.ensure_lookup_table();before=len(bm.faces);bmesh.ops.delete(bm,geom=[bm.faces[j]for j in r['face_indices']],context='FACES_ONLY');assert before-len(bm.faces)==len(r['face_indices']);bm.to_mesh(p.data);bm.free();p.data.update()
 rep['isolations'].append({'script':script.name,'deletedExactFaces':len(r['face_indices']),'uniqueMatch':True})
# Verify no current mode hotel geometry conflicts before append, only same mapped terrain below 0.
coverageScript=J/'signal-south-orient-hotel-1759/audit_orient_coverage.py'
runpy.run_path(str(coverageScript));coverage=json.load(open(J/'signal-south-orient-hotel-1759/orient-coverage-audit-private.json'));assert len(coverage)==44 and all(q['hit']=='1656 continuous graded mapped terrain' and -4<q['y']<-3 for q in coverage),(mode,coverage)
treeScript=J/'signal-south-roadside-canopy-1762/audit_south_tree_roots.py'
runpy.run_path(str(treeScript));rootAudit=json.load(open(J/'signal-south-roadside-canopy-1762/south-root-audit-private.json'));assert all(not q['nearElevatedGeometry'] and all(r['object']=='1656 continuous graded mapped terrain' and -5.7<r['y']<-5.4 for r in q['rays']) for q in rootAudit.values())
rep['treeRootTerrainRays']=sum(len(q['rays'])for q in rootAudit.values())
assert not any(name in bpy.data.objects for name in names)
with bpy.data.libraries.load(str(source),link=False) as (src,dst):
 assert all(n in src.objects for n in names),[(n,n in src.objects)for n in names]
 dst.objects=names
for o in dst.objects:
 assert o and o.type=='MESH';s.collection.objects.link(o)
 # Physical material only, preserve source palette and world geometry; modes use their existing lights.
 # Avoid implausible emissive room lighting during day. Night retains subtle physically modeled lamps.
 if mode=='day':
  for m in o.data.materials:
   if m and m.use_nodes:
    for n in m.node_tree.nodes:
     if n.type=='BSDF_PRINCIPLED' and 'Emission Strength' in n.inputs:n.inputs['Emission Strength'].default_value=0.
def hashworld(o):
 v=np.asarray([tuple(o.matrix_world@q.co)for q in o.data.vertices],dtype='<f4');f=np.asarray([j for p in o.data.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
rep['worldMeshSHA256']={o.name:hashworld(o) for o in dst.objects};rep['orientFootprintTerrainHits']=44
for i in ids:look(plan[i]);render(i+'-candidate')
s.render.use_border=False;s.render.use_crop_to_border=False;v=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C0=np.array(v['xyz']);T=C0.copy();T[[0,2]]+=np.array([.4817454,.8763112])*20;T[1]+=.4;c.location=w(C0);c.rotation_euler=(w(T)-c.location).to_track_quat('-Z','Y').to_euler();c.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk');bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-south-physical-1766.blend'))
