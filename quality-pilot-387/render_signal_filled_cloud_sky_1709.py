"""Smoothly fill source sky-projection holes with source-derived cloud plate
and plausible textured overcast cloud deck outside the source frustum. 
Always restore visible west/context assets for west/north renders.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-overcast-sky-1707';O=J/'signal-overcast-sky-1709';D=J/'signal-native-day-1706';Q=J/'signal-day-skyline-1706';s=bpy.context.scene;cam=s.camera
old=s.world;new=old.copy();new.name='1709 source sky with coherent cloud completion';N=new.node_tree.nodes;L=new.node_tree.links
im=next(n for n in N if n.type=='TEX_IMAGE'and n.image and 'sky165-source-private' in n.image.name);im.image=bpy.data.images.load(str(O/'sky165-filled-plate-private.png'));im.image.alpha_mode='STRAIGHT'
bg=next(n for n in N if n.type=='BACKGROUND');mix=bg.inputs['Color'].links[0].from_node;fallback=mix.inputs[1].links[0].from_socket
tex=next(n for n in N if n.bl_idname=='ShaderNodeTexCoord')
r=N.new('ShaderNodeVectorMath');r.operation='SCALE';r.inputs['Scale'].default_value=-1;L.new(tex.outputs['Normal'],r.inputs[0]);sp=N.new('ShaderNodeSeparateXYZ');L.new(r.outputs['Vector'],sp.inputs[0])
def mf(op,a,b):
 n=N.new('ShaderNodeMath');n.operation=op
 for i,v in enumerate([a,b]):
  if hasattr(v,'bl_idname'):L.new(v,n.inputs[i])
  else:n.inputs[i].default_value=v
 return n.outputs[0]
# Layer-like angular cloud deck; perspective compression at shallow angles
# blended into existing broad horizon color to avoid periodic repetitions.
z=mf('MAXIMUM',sp.outputs['Z'],.12);u=mf('ADD',mf('MULTIPLY',mf('DIVIDE',sp.outputs['X'],z),.28),.5);v=mf('ADD',mf('MULTIPLY',mf('DIVIDE',sp.outputs['Y'],z),.28),.5)
uv=N.new('ShaderNodeCombineXYZ');L.new(u,uv.inputs['X']);L.new(v,uv.inputs['Y']);deck=N.new('ShaderNodeTexImage');deck.image=bpy.data.images.load(str(O/'sky-cloud-fallback-tile-private.png'));deck.extension='REPEAT';L.new(uv.outputs[0],deck.inputs[0])
gate=mf('MINIMUM',1.,mf('MAXIMUM',0.,mf('MULTIPLY',mf('SUBTRACT',sp.outputs['Z'],.07),6.5)));blend=N.new('ShaderNodeMixRGB');L.new(gate,blend.inputs[0]);L.new(fallback,blend.inputs[1]);L.new(deck.outputs['Color'],blend.inputs[2]);L.new(blend.outputs[0],mix.inputs[1])
s.world=new;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-unified-day-cloud-completed-1709.blend'))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=False
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
prefix=('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')
hidden=[]
def east_optimize(on):
 global hidden
 if on:
  hidden=[x for x in s.objects if x.type=='MESH' and not x.hide_render and x.name.startswith(prefix)]
  for x in hidden:x.hide_render=True
 else:
  for x in hidden:x.hide_render=False
  hidden=[]
def view(q):
 W,H=q['W'],q['H'];z=900/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def walking(c,fw,small=False):
 cam.location=w(c);cam.rotation_euler=(w(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=720 if small else 900;s.render.resolution_y=480 if small else 600
rep={'limits':'Original source sky strong core preserved, unknown areas source-derived cloud quilting, exterior directional cloud deck approximation, not a measured complete HDR sky. Same unified CP847 physical geometry; west/north actual views use full saved scene visibility without east-view simplification.','actualViews':[]}
def render(label):
 s.render.filepath=str(O/(label+'-filled-quality.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y],'eastOnlyHiddenObjects':len(hidden)});(O/'cloud-plate-render-public.json').write_text(json.dumps(rep,indent=2))
east_optimize(True);q=json.load(open(Q/'commons165-calibration-private.json'));view(q);render('commons165')
rows={r['name']:r for r in json.load(open(D/'day-current-depth-private.json'))['rows']};view(rows['day-north-color']);render('day-north-reserve')
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c
walking(c,fw);render('walk-east');walking(c+[-.45,0,-4.],fw);render('walk-translated')
east_optimize(False);walking(c,np.array([-25.,-2.,5.]),True);render('walk-west-full');walking(c,np.array([-.15,0.,-1.]),True);render('walk-north-full')
