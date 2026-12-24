"""Calibrated camera test and genuinely translated view, world/light variants.
Scene geometry unchanged across modes. No fitting to held-out appearances."""
import bpy,json,sys,math,os
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
root=Path.cwd();out=root/'quality-pilot-387';s=bpy.context.scene;cam=s.camera
argv=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
heading=argv[0] if len(argv)>0 else 'west';mode=argv[1] if len(argv)>1 else 'dusk';size=int(argv[2]) if len(argv)>2 else 768;samples=int(argv[3]) if len(argv)>3 else 64;crowd='crowd' in argv
C=Matrix(((1,0,0),(0,0,-1),(0,1,0)));case=json.load(open(root/'bench-heldout-384/cases.json'))[0];P=Vector(case['view']['cameraWorldM']);R=Quaternion(case['view']['quatWXYZ']).to_matrix();axes=R.transposed()
if heading=='west':cameraTransform=C@axes@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))
else:
 direction={'east':Vector((1,.05,0)),'north':Vector((0,.02,-1)),'south':Vector((0,.02,1)),'west-lateral':Vector((-1,-.13,0))}[heading]
 if heading=='west-lateral':P.x-=2.4;P.z+=3.0;P.y-=2.4 # walking eye height, not source elevated camera
 cameraTransform=None
cam.location=C@P
if cameraTransform is not None:cam.rotation_euler=cameraTransform.to_euler()
else:cam.rotation_euler=(C@direction).to_track_quat('-Z','Y').to_euler()
cam.data.type='PERSP';cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(case['fov'])/2));cam.data.clip_end=5000
M=json.load(open(root/'release382/Full-scene/scene-manifest.json'));env=next(n for n in s.world.node_tree.nodes if n.type=='TEX_ENVIRONMENT');bg=next(n for n in s.world.node_tree.nodes if n.type=='BACKGROUND')
if mode=='day':
 env.image=bpy.data.images.load(str(root/'release382/Full-scene'/M['environment']['overcastDaySky']['file']),check_existing=True);bg.inputs['Strength'].default_value=1.25
 for o in bpy.data.objects:
  if o.type=='LIGHT':o.data.energy=.8 if o.data.type=='SUN' else 0
elif mode=='night':
 env.image=bpy.data.images.load(str(root/'release382/Full-scene'/M['lightingVariants']['night']['skyFile']),check_existing=True);bg.inputs['Strength'].default_value=.28
 for o in bpy.data.objects:
  if o.type=='LIGHT':o.data.energy=0 if o.data.type=='SUN' else 140
 for o in bpy.data.objects:
  if o.name.startswith('landmark ') and o.type=='MESH':
   for m in o.data.materials:
    if m and m.use_nodes:
     p=m.node_tree.nodes.get('Principled BSDF')
     if p:
      p.inputs['Emission Color'].default_value=(.28,.16,.065,1);p.inputs['Emission Strength'].default_value=.10
elif mode=='dusk':pass
else:raise ValueError(mode)
for o in bpy.data.objects:
 if o.name.startswith('synthetic visitor'):o.hide_render=not crowd
s.render.resolution_x=s.render.resolution_y=size;s.render.resolution_percentage=100;s.cycles.samples=samples;s.cycles.use_denoising=False;s.render.filepath=str(out/f'refined-{heading}-{mode}-{size}-{samples}'+('-crowd' if crowd else '')+'.png') if False else str(out/(f'refined-{heading}-{mode}-{size}-{samples}'+('-crowd' if crowd else '')+'.png'))
bpy.ops.render.render(write_still=True)
