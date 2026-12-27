"""Independently render two root-fixed local tree corrections trained on six other photos."""
import bpy,numpy as np,json,time,shutil
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';B=J/'signal-south-historic-render-1900';O=J/'signal-historic-occlusion-render-1905';O.mkdir(exist_ok=True)
cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};fit=json.load(open(J/'signal-historic-occlusion-1902/tree-fit-public.json'));s=bpy.context.scene;c=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
rep={'limits':'Scale only two inferred trees at unchanged supported roots, using exact training BVH classification. No reserve-driven scale selection.','views':[],'transforms':[]}
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':name,'seconds':time.time()-now});print(name,time.time()-now,flush=True)
def look(i,crop):
 q=cams[i];assert q['role']=='local reserve';c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
broad=[465,125,1100,585];upper=[600,0,1100,420]
for i in [78,82]:look(i,broad);render(f'{i}-broad-baseline')
for i in [74,76,80]:shutil.copy2(B/f'{i}-candidate.png',O/f'{i}-upper-baseline.png')
shutil.copy2(B/'eye-candidate.png',O/'eye-baseline.png')
for q in fit['selected']['scales']:
 root=w([q['rootXZ'][0],q['rootY'],q['rootXZ'][1]]);T=Matrix.Translation(root)@Matrix.Diagonal((q['xyScale'],q['xyScale'],q['zScale'],1))@Matrix.Translation(-root)
 assert (T@root-root).length<1e-4
 for name in q['objects']:
  o=bpy.data.objects[name];old=[list(z)for z in o.matrix_world];o.matrix_world=T@o.matrix_world
  rep['transforms'].append({'object':name,'baselineMatrix':old,'selectedMatrix':[list(z)for z in o.matrix_world],'rootXYZ':[q['rootXZ'][0],q['rootY'],q['rootXZ'][1]]})
bpy.context.view_layer.update()
for i in [74,76,80]:look(i,upper);render(f'{i}-upper-candidate')
for i in [78,82]:look(i,broad);render(f'{i}-broad-candidate')
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.18*25,3.,.98*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*690/1050;s.cycles.samples=32;render('eye-candidate')
(O/'tree-render-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-historic-canopy-1905.blend'))
