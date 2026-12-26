"""Source-constrained Bund Center body affine, narrowed independent pane
quads and bounded inferred pale collar. Preserve actual crown; no depth/
height claim from source-only apparent ratios."""
import bpy,numpy as np,json,time,sys
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-center-structure-candidate-1719';B=J/'signal-bund-center-collar-candidate-1724';O=J/'signal-bund-frame-render-1734';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;r=json.load(open(A/'bund-body-alignment-public.json'));tr=r['transformBlenderXY'];cx,cy=tr['center'];dx,dy=tr['shift'];k=tr['scale'];aff=Matrix(((k,0,0,cx*(1-k)+dx),(0,k,0,cy*(1-k)+dy),(0,0,1,0),(0,0,0,1)))
objs=[bpy.data.objects[n]for n in r['modifiedObjects']];old={o.name:o.matrix_world.copy()for o in objs};assert len(objs)==16
for o in objs:o.matrix_world=aff@old[o.name]
bpy.context.view_layer.update()
sys.path.insert(0,str(B));from apply_pane_candidate_only import apply_panes
panes=apply_panes(s,str(B/'pane-quad-coordinates-private.json'))
# Material category is evaluated before Blender truncates the new material name.
# Clear photo-derived projection on revised surfaces, use actual source-informed
# contrast not uncalibrated tinted photographic UV.
def material(name,rgb,rough,metal=0,emit=0):
 m=bpy.data.materials.new(name);m.use_nodes=True;b=next(n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;b.inputs['Emission Color'].default_value=(.85,.56,.27,1);b.inputs['Emission Strength'].default_value=emit;m.cycles.emission_sampling='NONE';return m
stone=material('1734 source contrast Bund pale limestone',[.43,.43,.45],.62);spandrel=material('1734 Bund exposed pale structural backing estimated',[.36,.37,.39],.66);glass=material('1734 source contrast Bund cool charcoal glazing',[.085,.10,.13],.28,.12);lit=material('1734 Bund occupied warm glazing approximate',[.09,.10,.12],.28,.1,.065)
scope=[]
for o in objs:
 if o.data.users>1:o.data=o.data.copy()
 for i,m in enumerate(list(o.data.materials)):
  if m is None:continue
  name=m.name.lower()
  if 'occupied' in name or 'warm light' in name:q=lit
  elif 'glaz' in name or 'glass' in name or 'pane' in name or 'window' in name:q=glass
  elif 'spandrel' in name or 'dark concrete' in name:q=spandrel
  elif 'stone' in name or 'limestone' in name or 'pier' in name:q=stone
  else:raise RuntimeError('Uncategorized exact Bund material: '+m.name)
  scope.append({'object':o.name,'slot':i,'old':m.name,'new':q.name});o.data.materials[i]=q
V=[];F=[]
for line in open(B/'bounded-light-stone-collar.obj'):
 if line.startswith('v '):V.append([float(x)for x in line.split()[1:4]])
 elif line.startswith('f '):F.append([int(x.split('/')[0])-1 for x in line.split()[1:]])
cm=bpy.data.meshes.new('1734 bounded pale transition collar');cm.from_pydata(V,[],F);cm.update();coll=bpy.data.objects.new('1734 inferred light-stone collar under existing crown',cm);s.collection.objects.link(coll);cm.materials.append(stone)
rep={'limits':'Measured silhouette body-only correction and 3608 geometrically matched pane quads; brightness fraction source~60% vs prior pale backing46–47%, not exact window material segmentation. Bounded pale collar merely reduces exposed dark overhang; actual rim altitude untriangulated and crown unchanged. Rejected dense/photo atlas not used. No routine region edits outside exact body objects.','paneAudit':panes,'materialScope':scope,'collarVertexCount':len(V),'collarFaces':len(F),'actualViews':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.10;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))}
def render(label):
 s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'bund-frame-render-public.json').write_text(json.dumps(rep,indent=2))
for label,i,crop in [('reserve2','2248926842645933',[160,265,290,435]),('reserve3','1778329123243485',[70,235,195,385])]:
 q=rows[i];assert q['role']=='appearance-reserve';cam.location=w(q['candidateCameraLocalM']);cam.rotation_euler=(w([153,16,500])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*410/800;s.render.resolution_x=800;s.render.resolution_y=650;x0,y0,x1,y1=crop;s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=(650-y1)/650;s.render.border_max_y=(650-y0)/650;render(label+'-pane-collar')
s.render.use_border=False;s.render.use_crop_to_border=False;cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));C=np.array(cfg['actualWalkingHeightCameraXYZ']);cam.location=w(C);cam.rotation_euler=w([-25.,-2.,5.]).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=600;render('actual-upper-west')
bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-bund-frame-candidate-1734.blend'))
