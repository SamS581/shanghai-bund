"""Actual same-camera cropped raw render validation at two extra local reserve viewpoints.
Uses exact same CP937 geometry and compares material only. Source45/62 not used in water color fit."""
import bpy,json,numpy as np,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-water-1951';q=json.load(open(O/'water-extra-cameras-public.json'));s=bpy.context.scene;c=s.camera;m=bpy.data.materials['1689 physical Huangpu satin-ripple'];n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF')
# Bounds selected from source only, away from rail/crowd/shore. y down.
bounds={62:[642,328,818,430],45:[70,330,620,440]}
s.render.resolution_percentage=100;s.render.use_border=True;s.render.use_crop_to_border=True;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def w(p):return Vector((p[0],-p[2],p[1]))
rep={'limits':'Actual cropped render. Source-only fixed rectangles on visible water; prior project-source use unknown. Local extra reserve source not used in material fit. Water dynamics and full realism unverified.','boundsSourcePixels':bounds,'views':[]}
def render(which):
 for Q in q:
  i=Q['row'];x0,y0,x1,y1=bounds[i];W,H=Q['W'],Q['H'];c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=W;s.render.resolution_y=H;c.data.lens=36*Q['F']/W
  s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=1-y1/H;s.render.border_max_y=1-y0/H
  s.render.filepath=str(O/f'water-extra-{i}-{which}.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'row':i,'variant':which,'seconds':time.time()-t});(O/'water-extra-renders-public.json').write_text(json.dumps(rep,indent=2))
render('prior')
assert b.inputs['Emission Strength'].is_linked
n['Math'].inputs[1].default_value=.155;b.inputs['Emission Color'].default_value=(.47,.435,.414,1);b.inputs['Base Color'].default_value=(.045,.061,.065,1);b.inputs['Roughness'].default_value=.13
n['1670 wind wave normal'].inputs['Strength'].default_value=.30;n['1670 capillary ripple normal'].inputs['Strength'].default_value=.40;n['Bump'].inputs['Strength'].default_value=.28;l.new(n['Bump'].outputs['Normal'],n['Bump.001'].inputs['Normal'])
render('balanced')
