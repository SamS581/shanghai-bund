"""Render calibrated independent/training shoreline camera views in physical
scene for water appearance comparison. No source pixels rendered as backdrop.
Dynamic water is evaluated statistically rather than matching individual ripples."""
import bpy,numpy as np,json,sys
from pathlib import Path
from mathutils import Matrix,Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';R=J/'signal-near-rail-1967'
i=int(sys.argv[-2]);tag=sys.argv[-1]
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C']
q={int(x['row']):x for x in json.loads((R/'east-water-source-camera-private.json').read_text())}[i]
A=np.asarray(q['cameraFrame']);B=np.array([[1,0,0],[0,0,-1],[0,1,0]])
s=bpy.context.scene;cam=s.camera;cam.location=Vector(B@C[i]);cam.rotation_euler=Matrix(B@A.T@np.diag([1,-1,-1])).to_euler()
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36*q['focalPx']/1200;cam.data.shift_x=cam.data.shift_y=0
s.cycles.samples=32;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True
s.render.use_simplify=True;s.cycles.texture_limit_render='512';s.cycles.use_persistent_data=False
s.render.resolution_x=800;s.render.resolution_y=600;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False
if i==54 and tag=='ripples':
 deps=bpy.context.evaluated_depsgraph_get();records=[]
 for label,px in [('near shade',(83,245)),('forward shade',(687,255))]:
  for dx,dy in [(0,0),(-6,0),(6,0),(0,-5),(0,5)]:
   u,v=px[0]+dx,px[1]+dy;f=q['focalPx']*800/1200
   direction=Vector(B@A.T@np.array([(u+.5-400)/f,(v+.5-300)/f,1.])).normalized()
   hit,loc,n,face,o,m=s.ray_cast(deps,cam.location,direction,distance=1000)
   if not hit: continue
   material=o.data.materials[o.data.polygons[face].material_index] if o.type=='MESH' and face<len(o.data.polygons) and len(o.data.materials)>0 else None
   nd=next((x for x in material.node_tree.nodes if x.type=='BSDF_PRINCIPLED'),None) if material and material.use_nodes else None
   records.append({'label':label,'pixels':[u,v],'object':o.name,'face':face,'point':list(loc),'material':material.name if material else None,'materialColor':list(nd.inputs['Base Color'].default_value) if nd else None,'emissionColor':list(nd.inputs['Emission Color'].default_value) if nd else None,'emissionStrength':float(nd.inputs['Emission Strength'].default_value) if nd else None})
 (R/'east-water-near-lantern-ray-audit-private.json').write_text(json.dumps(records,indent=2))
 print('lantern rays',[(j['label'],j['object'],j['material'],j['emissionStrength']) for j in records],flush=True)
if tag in ('ripples','ripples-strong'):
 import runpy
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_physical_river_ripples_2004.py'))
 print(json.dumps(mod['apply_ripples'](stronger=tag=='ripples-strong')),flush=True)
if tag=='analytic':
 import runpy
 mod=runpy.run_path(str(Path.cwd()/'quality-pilot-387/build_signal_physical_river_analytic_normals_2004.py'))
 print(json.dumps(mod['apply_analytic']()),flush=True)
s.render.filepath=str(R/f'east-water-{q["part"]}{i}-{tag}-render-private.png');bpy.ops.render.render(write_still=True)
