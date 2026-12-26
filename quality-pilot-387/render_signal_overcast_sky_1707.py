"""Directional source-informed overcast sky on the shared 3D scene.
Actual cloud radiance cropped from qualified 2024 source; inferred sky
elsewhere with source-matched luminance. Sky is direction at infinity,
not a panorama pasted over 3D architecture; current geometry untouched.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-overcast-sky-1707';U=J/'signal-unified-modes-1708';D=J/'signal-native-day-1706';Q=J/'signal-day-skyline-1706';s=bpy.context.scene;cam=s.camera
stats=json.load(open(A/'sky-source-stats-public.json'));q=json.load(open(Q/'commons165-calibration-private.json'))
base=s.world;new=base.copy();new.name='1707 angular source overcast cloud sky';new.use_nodes=True;N=new.node_tree.nodes;L=new.node_tree.links;bg=next(p for p in N if p.type=='BACKGROUND')
for link in list(bg.inputs['Color'].links):L.remove(link)
def mathf(op,a,b=None):
 p=N.new('ShaderNodeMath');p.operation=op
 for i,v in enumerate([a,b]):
  if v is None:continue
  if hasattr(v,'bl_idname'):L.new(v,p.inputs[i])
  else:p.inputs[i].default_value=v
 return p.outputs[0]
def vec(op,a,b):
 p=N.new('ShaderNodeVectorMath');p.operation=op
 if hasattr(a,'bl_idname'):L.new(a,p.inputs[0])
 else:p.inputs[0].default_value=a
 dest=p.inputs['Scale']if op=='SCALE'else p.inputs[1]
 if hasattr(b,'bl_idname'):L.new(b,dest)
 else:dest.default_value=b
 return p.outputs['Value'] if op=='DOT_PRODUCT'else p.outputs['Vector']
tex=N.new('ShaderNodeTexCoord')
# Verified by separate 64x64 world-ray test from +X: Normal points
# against the outgoing view, so invert before source angular projection.
ray=vec('SCALE',tex.outputs['Normal'],-1.)
right=vec('DOT_PRODUCT',ray,q['rightBlender']);down=vec('DOT_PRODUCT',ray,q['downBlender']);depth=vec('DOT_PRODUCT',ray,q['forwardBlender'])
u=mathf('ADD',mathf('MULTIPLY',mathf('DIVIDE',right,depth),q['fx']/q['W']),q['cx']/q['W'])
v=mathf('SUBTRACT',1.,mathf('ADD',mathf('MULTIPLY',mathf('DIVIDE',down,depth),q['fy']/q['H']),q['cy']/q['H']))
uv=N.new('ShaderNodeCombineXYZ');L.new(u,uv.inputs['X']);L.new(v,uv.inputs['Y']);im=N.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(A/'sky165-source-private.png'));im.image.alpha_mode='STRAIGHT';im.extension='CLIP';L.new(uv.outputs[0],im.inputs[0]);gate=mathf('MULTIPLY',im.outputs['Alpha'],mathf('GREATER_THAN',depth,.07))
# Broad source-calibrated overcast fallback. Noise on unit direction is
# continuous at azimuth wrap; no screen-space cloud texture.
noise=N.new('ShaderNodeTexNoise');noise.noise_dimensions='3D';noise.inputs['Scale'].default_value=4.0;noise.inputs['Detail'].default_value=3.5;noise.inputs['Roughness'].default_value=.6;L.new(ray,noise.inputs['Vector'])
noise2=N.new('ShaderNodeTexNoise');noise2.noise_dimensions='3D';noise2.inputs['Scale'].default_value=18.;noise2.inputs['Detail'].default_value=2.5;noise2.inputs['Roughness'].default_value=.52;L.new(ray,noise2.inputs['Vector'])
cloud=mathf('ADD',mathf('MULTIPLY',noise.outputs['Fac'],.85),mathf('MULTIPLY',noise2.outputs['Fac'],.15))
def lin(v):
 a=np.array(v);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
ram=N.new('ShaderNodeValToRGB');ram.color_ramp.interpolation='EASE';dr=stats['source165'];ram.color_ramp.elements[0].position=.27;ram.color_ramp.elements[0].color=(*lin(dr['p10SRGB']),1);ram.color_ramp.elements[1].position=.73;ram.color_ramp.elements[1].color=(*lin(dr['p90SRGB']),1);ram.color_ramp.elements.new(.50).color=(*lin(dr['medianSRGB']),1);L.new(cloud,ram.inputs[0]);mix=N.new('ShaderNodeMixRGB');L.new(gate,mix.inputs[0]);L.new(ram.outputs['Color'],mix.inputs[1]);L.new(im.outputs['Color'],mix.inputs[2]);L.new(mix.outputs[0],bg.inputs['Color']);bg.inputs['Strength'].default_value=1.
s.world=new;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(A/'signal-unified-day-overcast-sky-1707.blend'))
# Actual camera tests, use raw identical render settings. Sky source165 is
# training, previous day-north-color is wholly color reserve.
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=14;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=False
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):ob.hide_render=True
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
def view(q):
 W,H=q['W'],q['H'];z=900/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def walking(c,fw):
 cam.location=w(c);cam.rotation_euler=(w(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=900;s.render.resolution_y=600
rep={'skyTrain':'Commons 165 2024 CC BY-SA4.0 by メイド理世','skyReference':'Commons 163 separate unregistered actual clouds, same weather','stats':stats,'limits':'Calibrated LDR colors and angular real cloud source in qualified direction. Inferred direction-continuous procedural fallback elsewhere, no measured HDR radiance or weather continuity. Uses same selected CP847 local geometry in both cases. Day facade transfer CP1706 remains approximate.','actualViews':[]}
def render(label,candidate):
 s.world=new if candidate else base;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.render.filepath=str(A/(label+'-'+('cloud'if candidate else 'flat')+'-quality.png'));t0=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'candidate':candidate,'seconds':time.time()-t0,'resolution':[s.render.resolution_x,s.render.resolution_y]});(A/'overcast-sky-render-public.json').write_text(json.dumps(rep,indent=2))
view(q)
for en in(False,True):render('commons165',en)
rows={r['name']:r for r in json.load(open(D/'day-current-depth-private.json'))['rows']};view(rows['day-north-color'])
for en in(False,True):render('day-north-reserve',en)
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c
walking(c,fw)
for en in(False,True):render('walk-east',en)
walking(c+[-.45,0,-4.],fw);render('walk-translated',True)
# West view preserves nearby buildings and new local scenery. No source
# color claim from this translated ordinary walk.
walking(c,np.array([-25.,-2.,5.]));render('walk-west',True)
