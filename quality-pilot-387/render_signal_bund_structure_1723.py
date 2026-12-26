"""Body-only Bund Center silhouette correction from independent fitted multiview
evidence. Separate baseline native, physical old, physical corrected. Crown fixed."""
import bpy,json,time,numpy as np
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-bund-center-structure-candidate-1719';O=J/'signal-bund-structure-render-1723';O.mkdir(exist_ok=True);s=bpy.context.scene;cam=s.camera;r=json.load(open(A/'bund-body-alignment-public.json'));tr=r['transformBlenderXY'];cx,cy=tr['center'];dx,dy=tr['shift'];k=tr['scale'];aff=Matrix(((k,0,0,cx*(1-k)+dx),(0,k,0,cy*(1-k)+dy),(0,0,1,0),(0,0,0,1)))
objs=[bpy.data.objects[n]for n in r['modifiedObjects']];assert len(objs)==16;old={o.name:o.matrix_world.copy()for o in objs};oldm={o.name:list(o.data.materials)for o in objs};preserved={n:bpy.data.objects[n].matrix_world.copy()for n in r['unchangedObjects'] if n in bpy.data.objects}
# Only replace old projective shader by existing physically authored BSDF, if present.
cache={};matrep=[]
def phys(m):
 if not m:return m
 if m.name in cache:return cache[m.name]
 if not m.use_nodes:return m
 nd=m.node_tree.nodes;imgs=[n.image.name for n in nd if n.type=='TEX_IMAGE'and n.image];outs=[n for n in nd if n.type=='OUTPUT_MATERIAL'and n.is_active_output];bs=[n for n in nd if n.type=='BSDF_PRINCIPLED']
 if not imgs or not bs or not outs:
  cache[m.name]=m;return m
 q=m.copy();q.name='1723 physical body-only fallback '+m.name;ln=q.node_tree.links;nd=q.node_tree.nodes;out=next(n for n in nd if n.type=='OUTPUT_MATERIAL'and n.is_active_output);bb=[n for n in nd if n.type=='BSDF_PRINCIPLED'];b=next((n for n in bb if not n.inputs['Base Color'].is_linked),bb[0])
 for li in list(out.inputs['Surface'].links):ln.remove(li)
 ln.new(b.outputs[0],out.inputs['Surface']);matrep.append({'old':m.name,'fallback':q.name,'imageNodes':imgs,'chosenPrincipledBaseLinked':b.inputs['Base Color'].is_linked});cache[m.name]=q;return q
for o in objs:
 # Avoid shared mesh material list updates affecting unrelated objects.
 if o.data.users>1:o.data=o.data.copy()
pm={o.name:[phys(m)for m in oldm[o.name]]for o in objs}
# Source-informed contrast (not calibrated albedo), source atlas rejected.
srcCache={};srcRep=[]
def sourced(m):
 if m is None:return m
 if m.name in srcCache:return srcCache[m.name]
 name=m.name.lower()
 if any(k in name for k in ('glaz','glass','pane','window','dark charcoal','blue grey')):
  rgb=(.085,.10,.13);rough=.28;metal=.12;kind='cool dark glazing'
 elif any(k in name for k in ('stone','limestone','masonry','pier','light','beige','cream','concrete','spandrel','relief')):
  rgb=(.43,.43,.45);rough=.62;metal=0;kind='pale stone/structural relief'
 else:
  srcCache[m.name]=m;srcRep.append({'old':m.name,'classification':'unknown, preserve existing physical'});return m
 q=bpy.data.materials.new('1723 source contrast '+m.name);q.use_nodes=True;n=q.node_tree.nodes;l=q.node_tree.links;b=next(n for n in q.node_tree.nodes if n.type=='BSDF_PRINCIPLED');b.inputs['Base Color'].default_value=(*rgb,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal
 if 'occupied' in name or 'warm' in name:b.inputs['Emission Color'].default_value=(.85,.56,.27,1);b.inputs['Emission Strength'].default_value=.06
 q.cycles.emission_sampling='NONE';srcCache[m.name]=q;srcRep.append({'old':m.name,'new':q.name,'kind':kind,'nominalRGB':rgb,'roughness':rough});return q
sm={o.name:[sourced(m)for m in pm[o.name]]for o in objs}
def state(mode):
 for o in objs:
  o.matrix_world=(aff@old[o.name])if mode in ('new-physical','new-source') else old[o.name]
  for i,m in enumerate(sm[o.name] if mode=='new-source' else pm[o.name] if mode!='old-native' else oldm[o.name]):o.data.materials[i]=m
 bpy.context.view_layer.update()
 assert all((bpy.data.objects[n].matrix_world-m).magnitude<1e-5 if hasattr((bpy.data.objects[n].matrix_world-m),'magnitude') else np.max(np.abs(np.array(bpy.data.objects[n].matrix_world)-np.array(m)))<1e-5 for n,m in preserved.items())
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;cam.data.shift_x=cam.data.shift_y=0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
rows={r['id']:r for r in json.load(open(J/'signal-tower-daylight-candidate-1709/geometry-recovery-private/journey-registered-poses-1505-private.json'))};rep={'limits':'Two-dimensional silhouette supported body affine; hidden depth/footprint not surveyed. Native old projection disabled for physical corrected variant to avoid stale texture on moved surfaces. Crown and other objects unchanged.','changedObjects':list(old),'preservedCrownObjects':len(preserved),'materialFallbacks':matrep,'sourceInformedContrast':srcRep,'actualViews':[]}
tests=[('reserve2','2248926842645933',[160,265,290,435]),('reserve3','1778329123243485',[70,235,195,385])]
for label,k,crop in tests:
 q=rows[k];assert q['role']=='appearance-reserve';cam.location=w(q['candidateCameraLocalM']);cam.rotation_euler=(w([153,16,500])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*410/800;s.render.resolution_x=800;s.render.resolution_y=650;x0,y0,x1,y1=crop;s.render.border_min_x=x0/800;s.render.border_max_x=x1/800;s.render.border_min_y=(650-y1)/650;s.render.border_max_y=(650-y0)/650
 for mode in ['old-native','old-physical','new-physical','new-source']:
  state(mode);s.render.filepath=str(O/(label+'-'+mode+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'mode':mode,'cropXYXY':crop,'seconds':time.time()-t});(O/'bund-structure-render-public.json').write_text(json.dumps(rep,indent=2))
state('new-source');s.render.use_border=False;s.render.use_crop_to_border=False;bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-bund-body-candidate-1723.blend'))
