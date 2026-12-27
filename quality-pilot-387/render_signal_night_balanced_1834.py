"""Balanced source-range night lighting trial after A/B. Physical scene powers estimated.
No visible sky background or geometry changes. Preserve exact raw renders.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-night-light-test-1831';s=bpy.context.scene;c=s.camera;deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];bpy.context.view_layer.update()
def w(v):return Vector((v[0],-v[2],v[1]))
def eye(xz,heading,up=.65):
 inv=deck.matrix_world.inverted();ok,p,n,ix=deck.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,xz
 loc=np.array([xz[0],float((deck.matrix_world@p).z)+1.65,xz[1]]);q=loc+np.array([heading[0]*25,up,heading[1]*25]);c.location=w(loc);c.rotation_euler=(w(q)-c.location).to_track_quat('-Z','Y').to_euler();return loc.tolist()
masts=[o for o in s.objects if o.type=='LIGHT'and o.name.startswith('1807 bounded visual mast illumination')];assert len(masts)==3
for o in masts:o.data.energy=110*5.4
nodes=s.world.node_tree.nodes;bg=nodes.get('Background');b2=nodes.get('1831 inferred diffuse urban bounce');assert b2 and bg
b2.inputs['Strength'].default_value=bg.inputs['Strength'].default_value*4
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=48;s.cycles.adaptive_threshold=.075;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=640;s.render.resolution_y=400;c.data.lens=36*620/1050
views=[('west',[242.58,581.85],[-1,.32]),('forward',[240.,582.3],[.57,.82])]
report={'variant':'C','mastEnergyMultiplier':5.4,'diffuseEnvironmentMultiplier':4.0,'limits':'Balanced relative encoded appearance fit from training photo ranges and A/B test renders, no absolute photometry. Night sources unregistered; no camera-aligned MAE. Separate higher-sample raw walking render.','views':[]}
def render(name,xyz):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);report['views'].append({'label':name,'cameraXYZ':xyz,'seconds':time.time()-t,'samples':s.cycles.samples})
for lab,xz,d in views:render('C-'+lab,eye(xz,d))
s.render.resolution_x=960;s.render.resolution_y=600;s.cycles.samples=112;s.cycles.adaptive_threshold=.05
# Eye-height image is the same physical scene at higher samples, no denoising inside Blender.
render('C-west-high',eye(views[0][1],views[0][2]))
render('C-river-high',eye([249.,588.5],[.94,-.16]))
(O/'balanced-render-public.json').write_text(json.dumps(report,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-night-light-C-1834.blend'))
