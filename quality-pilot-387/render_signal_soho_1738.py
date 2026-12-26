"""Actual paired held-out camera and walking height validation of bounded Bund SOHO
tower replacement, western shore background only; exact proxy removal or stop."""
import bpy,numpy as np,json,time,runpy,bmesh
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-soho-context-candidate';O=J/'signal-bund-soho-render-1738';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;ag=json.load(open(A/'aggregate-audit.json'));plan=json.load(open(A/'comparison-camera-plan.json'))
res=runpy.run_path(str(A/'isolate_proxy.py'))['result']
(O/'actual-proxy-isolation-public.json').write_text(json.dumps({k:v for k,v in res.items()if k not in ('face_indices','vertex_indices')},indent=2))
assert res['status']=='unique exact disconnected proxy',res['status']
p=bpy.data.objects[res['object']];assert p.type=='MESH'
rep={'limits':'Only uniquely isolated disconnected proxy matching exact original OSM polygon, new source-constrained building outline and approximate vertical stone/glazing. Not surveyed exact floor count, rear facade, complete Bund SOHO complex, or route expansion. Real two whole-photo reserves and walking eye.','isolatedFaces':len(res['face_indices']),'actualViews':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def look(q):
 cam.location=w(q['camera_xyz']);cam.rotation_euler=(w(q['target_xyz'])-cam.location).to_track_quat('-Z','Y').to_euler();W,H=q['resolution'];cam.data.lens=36*q['focal_px']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=q['upper_tower_suggested_crop_xyxy'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'soho-render-public.json').write_text(json.dumps(rep,indent=2))
for id,q in plan.items():
 if not isinstance(q,dict) or q.get('role')!='appearance-reserve':continue
 look(q);render(id+'-baseline')
if p.data.users>1:p.data=p.data.copy()
bm=bmesh.new();bm.from_mesh(p.data);bm.faces.ensure_lookup_table();before=len(bm.faces);sel=[bm.faces[i]for i in res['face_indices']];bmesh.ops.delete(bm,geom=sel,context='FACES_ONLY');assert len(bm.faces)==before-len(res['face_indices']);bm.to_mesh(p.data);bm.free();p.data.update()
D=np.load(A/'bund-soho-0297-mesh.npz');V=D['vertices'];F=D['triangles'];M=D['material_ids']
mesh=bpy.data.meshes.new('1738 measured Bund SOHO tower candidate');mesh.from_pydata([tuple(w(v))for v in V],[],F.tolist());mesh.update()
for m in ag['material_palette']:
 mat=bpy.data.materials.new('1738 SOHO '+m['name']);mat.use_nodes=True;b=next(n for n in mat.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*m['base_color_linear'],1);b.inputs['Roughness'].default_value=m['roughness'];b.inputs['Metallic'].default_value=m.get('metallic',0)
 if 'emission_color_linear'in m:b.inputs['Emission Color'].default_value=(*m['emission_color_linear'],1);b.inputs['Emission Strength'].default_value=m['emission_strength'];mat.cycles.emission_sampling='NONE'
 mesh.materials.append(mat)
for f,mi in zip(mesh.polygons,M):f.material_index=int(mi)
obj=bpy.data.objects.new('1738 Bund SOHO 1287050297 exact bounded replacement',mesh);s.collection.objects.link(obj)
rep['newTriangles']=len(F)
for id,q in plan.items():
 if not isinstance(q,dict) or q.get('role')!='appearance-reserve':continue
 look(q);render(id+'-candidate')
s.render.use_border=False;s.render.use_crop_to_border=False;row=json.load(open(J/'signal-lantern-render-1712/lantern-render-public.json'))['cameras'][0];C=np.array(row['xyz']);dens=json.load(open(J/'signal-upper-crowd-density-1727/crowd-density-public.json'));station=np.array(dens['stationAxisXZ']);T=C.copy();T[[0,2]]+=station*20;T[1]+=.4;cam.location=w(C);cam.rotation_euler=(w(T)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*520/900;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-southwalk')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-soho-candidate-1738.blend'))
