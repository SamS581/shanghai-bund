"""Actual whole-shell rigid hotel candidate, source-only registration.
Compare four predeclared independent camera crops and natural translated eye height.
No source reserve data used in geometric or material fit. No panel added.
"""
import bpy,numpy as np,json,time
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-hotel-independent-source-1918';O=J/'signal-hotel-rigid-trial-1931';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-hotel-renderable-shell-1928/hotel-rigid-transform-public.json'));cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
s=bpy.context.scene;c=s.camera;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=6000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
rep={'limits':'Source-only whole building registration. All four actual reserve photos excluded from fit. Original interconnected body and native panels move together; existing topology/material preserved. No new panel or window detail yet.','crop':[820,0,1100,300],'views':[],'objects':[]}
def w(p):return Vector((p[0],-p[2],p[1]))
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':name,'seconds':time.time()-now});(O/'hotel-rigid-render-public.json').write_text(json.dumps(rep,indent=2))
def look(q):
 assert q['role']=='local reserve';c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True
 x0,y0,x1,y1=rep['crop'];s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render_all(name):
 for i in [62,64,70,72]:look(cams[i]);render(f'{i}-{name}')
 deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([242.3,586.7]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.23*25,3.5,.97*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=900;s.render.resolution_y=600;c.data.lens=36*690/1050;render(f'eye-{name}')
render_all('baseline')
P=np.asarray(R['centreXZ']);B=np.stack([R['alongXZ'],R['facingXZ']],axis=1);pivot=np.asarray(R['localPivotUD']);delta=np.asarray(R['translationUD']);theta=np.radians(R['rotationDeg']);Q=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
A0=B@Q@B.T;v=P-A0@P+B@(pivot+delta-Q@pivot);D=np.diag([1,-1]);A1=D@A0@D;v1=D@v
M=Matrix([[A1[0,0],A1[0,1],0,v1[0]],[A1[1,0],A1[1,1],0,v1[1]],[0,0,1,0],[0,0,0,1]])
objs=[o for o in s.objects if o.type=='MESH' and (o.name.startswith('1759 Oriental Hotel')or o.name.startswith('1760 fixed supported hotel wall'))];assert len(objs)==4,[o.name for o in objs]
assert all(o.parent not in objs for o in objs)
for o in objs:
 old=o.matrix_world.copy();o.matrix_world=M@old
 rep['objects'].append({'name':o.name,'faces':len(o.data.polygons),'transformBefore':[list(x)for x in old],'transformAfter':[list(x)for x in o.matrix_world]})
bpy.context.view_layer.update()
render_all('candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-hotel-rigid-trial-1931.blend'))
