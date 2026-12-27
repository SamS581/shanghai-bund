"""Replace the blurry planar dusk overlay with the existing connected 42k-face hotel shell.
Test fresh source-photo rows excluded from local material fit; do not translate the silhouette.
Train appearance from rectified source-derived stone median and existing real-size trim geometry.
"""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-hotel-material-reserve-1937';O=J/'signal-hotel-physical-detail-1937';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-hotel-renderable-shell-1928/hotel-masonry-color-public.json'));cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
s=bpy.context.scene;c=s.camera;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
rep={'limits':'Original silhouette/geometry stays unchanged; no whole building fit. Disable three blurry flat photo cladding panels only, expose existing actual physical window/trim geometry; training photo masonry color approximates diffuse color, not calibrated reflectance. Independent local material reserves rows 66/68/69, no fitting.','crop':[820,0,1100,300],'views':[],'hiddenCladding':[],'materials':[]}
def w(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-now});(O/'hotel-physical-detail-public.json').write_text(json.dumps(rep,indent=2))
def render_all(tag):
 for i,q in cams.items():
  assert q['role']=='local reserve';c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=rep['crop'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H;render(f'{i}-{tag}')
 deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([242.3,586.7]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;C=np.array([xz[0],float((deck.matrix_world@k).z)+1.65,xz[1]]);target=C+np.array([.23*25,3.5,.97*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=900;s.render.resolution_y=600;c.data.lens=36*690/1050;render(f'eye-{tag}')
render_all('baseline')
for o in s.objects:
 if o.name.startswith('1760 fixed supported hotel wall'):
  assert not o.hide_render;o.hide_render=True;rep['hiddenCladding'].append(o.name)
assert len(rep['hiddenCladding'])==3
rgb=np.asarray(R['masonry']['sRGB10_50_90'][1]);lin=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
for name,mult in [('1759 Oriental Hotel pale stone',1.),('1759 Oriental Hotel carved stone trim',1.08)]:
 m=bpy.data.materials[name];nodes=m.node_tree.nodes;links=m.node_tree.links
 for b in [n for n in nodes if n.type=='BSDF_PRINCIPLED']:
  old=list(b.inputs['Base Color'].default_value);color=np.clip(lin*mult,0,1)
  # Preserve existing linked textured material whenever present.
  if not b.inputs['Base Color'].is_linked:
   tex=nodes.new('ShaderNodeTexNoise');tex.inputs['Scale'].default_value=22.;tex.inputs['Detail'].default_value=3.;tex.inputs['Roughness'].default_value=.66
   coord=nodes.new('ShaderNodeTexCoord');links.new(coord.outputs['Object'],tex.inputs['Vector'])
   ramp=nodes.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].color=(*np.clip(color*.86,0,1),1);ramp.color_ramp.elements[1].color=(*np.clip(color*1.12,0,1),1);links.new(tex.outputs['Fac'],ramp.inputs['Fac']);links.new(ramp.outputs['Color'],b.inputs['Base Color'])
   if not b.inputs['Normal'].is_linked:
    bump=nodes.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.15;bump.inputs['Distance'].default_value=.012;links.new(tex.outputs['Fac'],bump.inputs['Height']);links.new(bump.outputs['Normal'],b.inputs['Normal'])
   b.inputs['Roughness'].default_value=.73;rep['materials'].append({'name':name,'oldColor':old,'newTrainingDerivedAlbedoCenter':color.tolist(),'roughness':.73,'physicalGrainApproxM':1/22})
m=bpy.data.materials['1759 Oriental Hotel warm gray glass']
for b in [n for n in m.node_tree.nodes if n.type=='BSDF_PRINCIPLED']:
 if not b.inputs['Base Color'].is_linked:
  old=list(b.inputs['Base Color'].default_value);b.inputs['Base Color'].default_value=(.125,.145,.16,1);b.inputs['Roughness'].default_value=.28;b.inputs['Metallic'].default_value=.06;b.inputs['IOR'].default_value=1.46
  rep['materials'].append({'name':m.name,'oldBaseColor':old,'newApproxGlassBase':[.125,.145,.16],'roughness':.28,'IOR':1.46})
bpy.context.view_layer.update();render_all('candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-hotel-physical-detail-trial-1937.blend'))
