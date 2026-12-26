"""Test decoupling broad, robust source color from authored metric stone
detail in the newly exposed lower plaza. No geometry changes."""
import bpy,numpy as np,json,time
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';D=J/'signal-paving-harmonized-1657';O=J/'signal-paving-harmonized-actual-1657';O.mkdir(exist_ok=True);s=bpy.context.scene
def world(v):return Vector((float(v[0]),float(-v[2]),float(v[1])))
ob=bpy.data.objects['1637 continuous paving bands candidate'];mats=[]
for i,m in enumerate(ob.data.materials):
 n=m.node_tree.nodes;l=m.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');em=next(a for a in n if a.type=='EMISSION');uv=n.new('ShaderNodeUVMap');uv.uv_map='Observed source atlas';tx=n.new('ShaderNodeTexImage');tx.image=bpy.data.images.load(str(D/f'material-{i}-lowfrequency-private.png'));l.new(uv.outputs[0],tx.inputs[0]);tx.extension='EXTEND'
 phys=next(a for a in n if a.type=='TEX_IMAGE'and a.image and 'basecolor' in a.image.name);ratio=n.new('ShaderNodeVectorMath');ratio.operation='SCALE';l.new(phys.outputs['Color'],ratio.inputs[0]);ratio.inputs['Scale'].default_value=1/(.20 if i<2 else .42)
 gain=n.new('ShaderNodeMixRGB');gain.blend_type='MULTIPLY';gain.inputs[0].default_value=.78;l.new(tx.outputs[0],gain.inputs[1]);l.new(ratio.outputs[0],gain.inputs[2]);l.new(gain.outputs[0],bs.inputs['Base Color']);l.new(gain.outputs[0],em.inputs[0]);em.inputs[1].default_value=.95
 mx=n.new('ShaderNodeMixShader');mx.inputs[0].default_value=.82;l.new(bs.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs[0]);mats.append(m.name)
# Exact same source camera, mask from actual first-hit geometry. No
# post-render pixel choice; raw sample stride 4. Both images same scene.
C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];cam=s.camera;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';s.render.resolution_x=1080;s.render.resolution_y=720;s.cycles.samples=16;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False
cases={'source65-context':(65,np.array([191.,-5.5,546.8]),850),'source62-context':(62,np.array([191.5,-4.1,518.]),720)}
stats=[]
for k,(i,t,F) in cases.items():
 c=C[i];cam.location=world(c);cam.rotation_euler=(world(t)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=36*F/1080;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
 M=np.full((180,270),-1,'i2')
 for y in range(180):
  for x in range(270):
   dd=cam.matrix_world.to_3x3()@Vector(((x*4+1.5-539.5)/F,(359.5-y*4-1.5)/F,-1));h,pt,no,fi,b,_=s.ray_cast(dg,cam.location,dd.normalized(),distance=500)
   if h and b==ob:M[y,x]=b.data.polygons[fi].material_index
 np.save(O/f'{k}-actual-matmask-private.npy',M)
 s.render.filepath=str(O/(k+'.png'));st=time.time();bpy.ops.render.render(write_still=True);stats.append({'id':k,'renderSeconds':time.time()-st,'actualFirstHitLowerSamples':int((M>=0).sum()),'byMaterial':[int((M==j).sum())for j in range(3)]})
(O/'harmonized-actual-public.json').write_text(json.dumps({'materialsChanged':mats,'views':stats,'limits':'Actual paired source-training cameras, no geometry changes. Full-coverage broad appearance fill and authored physical stone detail are inferred. No independent scene realism claim.'},indent=2))
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-harmonized-1657.blend'))
