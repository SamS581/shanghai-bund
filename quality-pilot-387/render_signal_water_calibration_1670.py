"""Bounded physical water material trials on registered source camera crops.
Uses source only for evaluation; no projected source-image water, reflective
scene geometry stays actual. Approximate effective suspended-light scatter
rather than claiming exact fluid or illumination simulation.
"""
import bpy,numpy as np,json,time,sys
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';J=p/'journey-expansion-1493';O=J/'signal-water-calibration-1670';O.mkdir(exist_ok=True)
D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');C=D['C']
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c0=np.array(cfg['actualWalkingHeightCameraXYZ']);delta=np.array(cfg['targetXYZ'])-c0
s=bpy.context.scene;cam=s.camera
def world(v): return Vector((float(v[0]),-float(v[2]),float(v[1])))
terr=bpy.data.objects['1656 continuous graded mapped terrain'];m=next(m for m in terr.data.materials if 'Huangpu water' in m.name);n=m.node_tree.nodes;l=m.node_tree.links;n.clear()
out=n.new('ShaderNodeOutputMaterial');b=n.new('ShaderNodeBsdfPrincipled');l.new(b.outputs[0],out.inputs['Surface']);b.inputs['IOR'].default_value=1.333;b.inputs['Metallic'].default_value=0;b.inputs['Specular IOR Level'].default_value=.5
g=n.new('ShaderNodeNewGeometry')
def rough_wave(name,scale,anis,detail,dist,strength,up=None):
    v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';v.inputs[1].default_value=anis;l.new(g.outputs['Position'],v.inputs[0])
    no=n.new('ShaderNodeTexNoise');no.name=name;no.inputs['Scale'].default_value=scale;no.inputs['Detail'].default_value=detail;no.inputs['Roughness'].default_value=.62;l.new(v.outputs[0],no.inputs[0])
    bu=n.new('ShaderNodeBump');bu.name=name+' normal';bu.inputs['Distance'].default_value=dist;bu.inputs['Strength'].default_value=strength;l.new(no.outputs['Fac'],bu.inputs['Height'])
    if up:l.new(up.outputs[0],bu.inputs['Normal'])
    return bu
coarse=rough_wave('1670 wind wave',.70,(.55,2.0,1),3.5,.27,.60)
fine=rough_wave('1670 capillary ripple',4.2,(.7,2.6,1),2.5,.036,.65,coarse);l.new(fine.outputs[0],b.inputs['Normal'])
# Full water scatter and roughness trial, constant across scene.
cases={'A':((.16,.12,.085,1),(.24,.175,.125,1),.11,.22,.16,.035),'B':((.24,.19,.14,1),(.38,.28,.21,1),.24,.24,.23,.045),'C':((.30,.23,.17,1),(.47,.36,.28,1),.38,.20,.27,.054),'D':((.21,.16,.12,1),(.60,.46,.36,1),.53,.19,.24,.052),'E':((.21,.16,.12,1),(.60,.46,.36,1),.53,.18,.26,.052),'F':((.21,.16,.12,1),(.60,.46,.36,1),.53,.19,.30,.062)}
# Additional deliberately anisotropic moving-water texture: wave fronts
# run broadly parallel to the bank, with non-periodic broken ridges.
# Modulate approximate ambient scatter and surface normals from the same
# world-space wave field, not from source pixels.
v=n.new('ShaderNodeVectorMath');v.operation='MULTIPLY';v.inputs[1].default_value=(2.9,.38,1.);l.new(g.outputs['Position'],v.inputs[0])
w=n.new('ShaderNodeTexNoise');w.inputs['Scale'].default_value=1.1;w.inputs['Detail'].default_value=2.5;w.inputs['Roughness'].default_value=.68;l.new(v.outputs[0],w.inputs[0])
vm=n.new('ShaderNodeVectorMath');vm.operation='MULTIPLY';vm.inputs[1].default_value=(1.3,.40,1.);l.new(g.outputs['Position'],vm.inputs[0])
band=n.new('ShaderNodeTexWave');band.wave_type='BANDS';band.bands_direction='X';band.wave_profile='SIN';band.inputs['Scale'].default_value=.48;band.inputs['Distortion'].default_value=4.8;band.inputs['Detail'].default_value=3.5;band.inputs['Detail Scale'].default_value=1.2;l.new(vm.outputs[0],band.inputs['Vector'])
blend=n.new('ShaderNodeMixRGB');blend.inputs[0].default_value=.34;l.new(w.outputs['Fac'],blend.inputs[1]);l.new(band.outputs['Fac'],blend.inputs[2])
mul=n.new('ShaderNodeMath');mul.operation='MULTIPLY_ADD';l.new(blend.outputs[0],mul.inputs[0])
second=n.new('ShaderNodeMath');second.operation='MULTIPLY_ADD';l.new(blend.outputs[0],second.inputs[0])
bextra=n.new('ShaderNodeBump');bextra.inputs['Distance'].default_value=.065;bextra.inputs['Strength'].default_value=.58;l.new(blend.outputs[0],bextra.inputs['Height']);l.new(fine.outputs[0],bextra.inputs['Normal'])
def apply(k):
    for sock in (b.inputs['Emission Strength'],b.inputs['Roughness'],b.inputs['Normal']):
        for link in list(sock.links):l.remove(link)
    a,e,es,rough,dist,f=cases[k];b.inputs['Base Color'].default_value=a;b.inputs['Emission Color'].default_value=e;b.inputs['Emission Strength'].default_value=es;b.inputs['Roughness'].default_value=rough;coarse.inputs['Distance'].default_value=dist;fine.inputs['Distance'].default_value=f
    if k in ('E','F'):
        mul.inputs[1].default_value=.34 if k=='E' else .55;mul.inputs[2].default_value=.36 if k=='E' else .255;l.new(mul.outputs[0],b.inputs['Emission Strength'])
        second.inputs[1].default_value=.13;second.inputs[2].default_value=.12;l.new(second.outputs[0],b.inputs['Roughness'])
        bextra.inputs['Distance'].default_value=.052 if k=='E' else .10;l.new(bextra.outputs[0],b.inputs['Normal'])
    else:l.new(fine.outputs[0],b.inputs['Normal'])
cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=24.;s.render.resolution_x=900;s.render.resolution_y=600;s.render.resolution_percentage=100;s.cycles.use_denoising=False;s.cycles.samples=12;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=True
def setcam(c):
 cam.location=world(c);cam.rotation_euler=(world(c+delta)-cam.location).to_track_quat('-Z','Y').to_euler()
def render(name):
 s.render.filepath=str(O/(name+'.png'));st=time.time();bpy.ops.render.render(write_still=True);return time.time()-st
args=sys.argv[sys.argv.index('--')+1:] if '--'in sys.argv else []
rows=[]
if args and args[0]=='full':
    k=args[1];apply(k);s.render.use_border=False;s.render.use_crop_to_border=False
    for i in (65,62,70):
        setcam(C[i]);rows.append({'variant':k,'camera':i,'seconds':render('source%d-%s-full'%(i,k))})
    for lab,shift in [('walk-eye',np.zeros(3)),('walk-translated',np.array([-.45,0,-4.]))]:
        setcam(c0+shift);rows.append({'variant':k,'camera':lab,'seconds':render(lab+'-'+k+'-full')})
    s.render.use_persistent_data=False;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-compact-water-1670.blend'))
else:
    s.render.use_border=True;s.render.use_crop_to_border=True;s.render.border_min_x=20/900;s.render.border_max_x=365/900;s.render.border_min_y=1-460/600;s.render.border_max_y=1-380/600
    setcam(C[65])
    for k in (args[1:] if args and args[0]=='sweep' else cases):
        apply(k);rows.append({'variant':k,'camera':65,'seconds':render('source65-'+k+'-crop')})
(O/('water-full-public.json' if args and args[0]=='full' else ('water-sweep-EF-public.json' if args else 'water-sweep-public.json'))).write_text(json.dumps({'variantParameters':cases,'views':rows,'limits':'Source65/62 and70 are not previous whole-photo holdouts. Crop comparisons are diagnostic; all water geometry, sky and reflected foreground/city objects remain physically rendered. Constant emission is a bounded ambient-scatter approximation, not physically measured optical properties.'},indent=2))
