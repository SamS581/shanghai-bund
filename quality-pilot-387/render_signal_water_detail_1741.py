"""Visually motivated dynamic multi-scale water normal trial. Preserves
actual selected river datum, skyline reflection, base color and roughness.
Apparent source luminance scale, not measured wave amplitudes/phase."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-native-water-detail-1737';O=J/'signal-water-detail-render-1741';O.mkdir(exist_ok=True)
s=bpy.context.scene;cam=s.camera;D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C'];cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
# exact water material slots only, no land/boat or projected source layer changes.
slots=[]
for o in s.objects:
 if o.type!='MESH' or o.hide_render:continue
 for i,m in enumerate(o.data.materials):
  if m and m.name.startswith('1689 physical Huangpu satin-ripple'):
   slots.append((o,i,m))
assert slots, 'Selected actual water material not found'
old={m.name:m for _,_,m in slots};variants={}
# Modest artistic surface relief. Wavelengths 1.35m apparent large scale
# and prior .18m optical fine detail, directional mix inferred.
waves=[(1.35,.014,22,.31),(.97,.011,66,2.1),(.62,.006,107,4.0),(.43,.004,152,1.3),(.25,.0022,38,5.0),(.184,.0013,89,3.8)]
def mat(m,fac):
 z=m.copy();z.name=f'1741 water directional shallow relief {fac:.2f}';n=z.node_tree.nodes;l=z.node_tree.links;p=next(x for x in n if x.bl_idname=='ShaderNodeBsdfPrincipled')
 prior=p.inputs['Normal'].links[0].from_socket if p.inputs['Normal'].is_linked else None
 geo=n.new('ShaderNodeNewGeometry');sumh=None
 def mn(op,x,y=None):
  nn=n.new('ShaderNodeMath');nn.operation=op
  for i,q in enumerate([x,y]):
   if q is None:continue
   if isinstance(q,(int,float)):nn.inputs[i].default_value=q
   else:l.new(q,nn.inputs[i])
  return nn.outputs[0]
 for wave,amp,angle,phase in waves:
  k=2*math.pi/wave;d=(math.cos(math.radians(angle))*k,math.sin(math.radians(angle))*k,0)
  dp=n.new('ShaderNodeVectorMath');dp.operation='DOT_PRODUCT';l.new(geo.outputs['Position'],dp.inputs[0]);dp.inputs[1].default_value=d
  # Playful analytic time parameter only, no physical fluid solver. Fixed frame during independent comparisons.
  tv=n.new('ShaderNodeValue');tv.label='Artistic ripple animation phase';drv=tv.outputs[0].driver_add('default_value').driver;drv.expression=f'{phase:.7f}+frame*{(.065*math.sqrt(wave)):.7f}'
  v=mn('MULTIPLY',mn('SINE',mn('ADD',dp.outputs['Value'],tv.outputs[0])),float(amp)*fac)
  sumh=v if sumh is None else mn('ADD',sumh,v)
 bump=n.new('ShaderNodeBump');bump.inputs['Distance'].default_value=1.;bump.inputs['Strength'].default_value=.65;l.new(sumh,bump.inputs['Height'])
 if prior is not None:l.new(prior,bump.inputs['Normal'])
 l.new(bump.outputs['Normal'],p.inputs['Normal']);return z
for fac in [.65,1.0]:variants[fac]={k:mat(m,fac) for k,m in old.items()}
def setm(fac):
 for o,i,m in slots:o.data.materials[i]=m if not fac else variants[fac][m.name]
rep={'limits':'Source optical wavelength and contrast constrain apparent texture only. All wave heights, angles, mix and temporal phase are inferred decorative procedural ripple. No measured fluid properties, moved water geometry, or source image reflection overlay.','slots':[(o.name,i,m.name)for o,i,m in slots],'wavesWavelengthAmplitudeDirectionPhase':waves,'actualViews':[]}
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.11;s.render.use_persistent_data=False;cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False;cam.data.shift_x=cam.data.shift_y=0
s.frame_set(1)
def render(label,c,fac):
 setm(fac);cam.location=w(c);cam.rotation_euler=(w(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;s.render.resolution_x=900;s.render.resolution_y=600;s.render.filepath=str(O/(label+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'label':label,'fac':fac,'seconds':time.time()-t});(O/'water-detail-render-public.json').write_text(json.dumps(rep,indent=2))
# Three candidates are deliberately evaluated separately from the training capture next.
for i in [65,62,70]:
 for fac in [0.,.65,1.]:
  render(f'source{i}-wave-{fac:.2f}',C[i],fac)
for fac in [.65,1.]:
 render(f'walk-wave-{fac:.2f}',c0,fac)
# Candidate materials packed, baseline selected until evaluation. Save no false selection.
setm(0.)
for mats in variants.values():
 for m in mats.values():m.use_fake_user=True
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-water-wave-variants-unselected-1741.blend'))
