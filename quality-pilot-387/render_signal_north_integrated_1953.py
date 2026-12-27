"""Combined dusk trial: validated fixed tower volume, source-bounded roof silhouette,
angularly supported river shading. Real rendered reserve and translated views."""
import bpy,json,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-integrated-1953';O.mkdir(exist_ok=True);T=J/'signal-north-construction-1951';W=J/'signal-north-water-1951';A=J/'signal-reintegrated-context-1941';sys.path.insert(0,str(Path.cwd()/'quality-pilot-387'))
from install_signal_water_directional_1953 import install
from refine_signal_north_roof_silhouettes_1953 import apply
s=bpy.context.scene;c=s.camera
water=install(bpy.data.materials['1689 physical Huangpu satin-ripple']);roof=apply(s,T)
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def w(p):return Vector((p[0],-p[2],p[1]))
def setcam(Q):
 c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];s.render.use_border=False;s.render.use_crop_to_border=False
rep={'limits':'Actual same-camera raw renders with tower and directional water, and translated actual walking eye. Angular water proxy is approximate; roof details inferred from training landmarks; no exact surveyed tower identity. Existing path geometry unchanged.','water':water,'roof':roof,'views':[]}
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'name':name,'seconds':time.time()-t});(O/'integrated-render-public.json').write_text(json.dumps(rep,indent=2))
Q57=json.load(open(A/'north-context-reserve57-public.json'));Q=json.load(open(W/'water-extra-cameras-public.json'))
setcam(Q57);render('source57-integrated')
setcam(next(x for x in Q if x['row']==45));render('source45-integrated')
setcam(next(x for x in Q if x['row']==62));x0,y0,x1,y1=642,328,818,430;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x0/840;s.render.border_max_x=x1/840;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600;render('source62-water-crop')
s.render.use_border=s.render.use_crop_to_border=False
ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];xz=np.array([192.,504.]);iv=ob.matrix_world.inverted();ok,p,no,ix=ob.ray_cast(iv@w([xz[0],10,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30);assert ok;C=np.array([xz[0],float((ob.matrix_world@p).z)+1.65,xz[1]])
c.location=w(C);f=np.array([.17,.025,-.985]);c.rotation_euler=(w(C+25*f)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;render('eye-north-integrated')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-integrated-1953.blend'))
