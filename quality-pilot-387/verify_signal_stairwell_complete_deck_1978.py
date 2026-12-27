"""Reopen exact packed candidate, independently verify actual physical deck
support below any railing and same calibrated reserve view. No navigation
collision assertion; two guard intersections separately recorded."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-near-rail-1967'
D=np.load(O/'stairwell-local-platform-private.npz');c=D['origin'];axis=D['along'];norm=D['normal'];fit=D['fit'];s=bpy.context.scene;cam=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def g(u,v):return fit[0]+fit[1]*u+fit[2]*v
ds=bpy.context.evaluated_depsgraph_get();points=[]
for v in [.32,1.1,2.3,3.15]:
 for u in np.linspace(-2.7,3,24):
  expected=g(u,v);p=c+u*axis+v*norm;p[1]=expected+2.2;pos=w(p);direction=Vector((0,0,-1));hitFloor=None;guards=0
  for i in range(32):
   hit,loc,n,ix,ob,mat=s.ray_cast(ds,pos,direction,distance=6.)
   if not hit:break
   if ob.name.startswith('1978') and 'guard' in ob.name.lower():guards+=1
   if ob.name=='1978 complete measured side platform floor' and n.z>.7:
    hitFloor=float(loc.z);break
   pos=loc+direction*.005
  points.append({'u':float(u),'v':v,'expected':float(expected),'deck':hitFloor,'guardIntersections':guards})
valid=[p for p in points if p['deck'] is not None];err=[p['deck']-p['expected'] for p in valid]
print('REOPEN FLOOR',len(valid),len(points),float(np.median(np.abs(err))),float(max(err)),sum(p['guardIntersections']>0 for p in points),flush=True)
assert len(valid)==96 and max(np.abs(err))<.025
frames=json.load(open(O/'wall-reserve-camera-frames-private.json'));q=frames['66'];plan=json.load(open(O/'stairwell-complete-deck-render-public.json'));x,y,X,Y=next(v['crop']for v in plan['views']if v['row']==66 and v['variant']=='cell')
C=np.array(q['C']);cam.location=w(C);cam.rotation_euler=(w(q['target'])-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.shift_x=cam.data.shift_y=0;cam.data.lens=36*q['F']/q['W']
s.render.resolution_x=q['W'];s.render.resolution_y=q['H'];s.render.resolution_percentage=50;s.render.use_border=s.render.use_crop_to_border=True;s.render.border_min_x=x/900;s.render.border_max_x=X/900;s.render.border_min_y=1-Y/600;s.render.border_max_y=1-y/600
s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='2048';s.render.use_persistent_data=False
images=[{'name':im.name,'packed':bool(im.packed_file)}for im in bpy.data.images if 'stairwell-local-platform-' in im.name];assert len(images)>=2 and all(i['packed'] for i in images)
(O/'stairwell-complete-deck-reopen-support-public.json').write_text(json.dumps({'limits':'Physical deck-only intersections below guards; not a collision or safety validation. Earlier candidate view camera is a fixed reserve.','validDeckPoints':len(valid),'totalPoints':len(points),'medianAbsoluteHeightResidualM':float(np.median(np.abs(err))),'maxAbsoluteHeightResidualM':float(max(np.abs(err))),'guardInterceptPoints':sum(p['guardIntersections']>0 for p in points),'packedImages':images},indent=2))
bpy.context.view_layer.update();s.render.filepath=str(O/'stairwell-complete-deck66-reopened-private.png');bpy.ops.render.render(write_still=True)
