"""Second local reserve crop for combined canopy/cabinet props at same camera pose.
Restore prior synthetic actor positions for baseline; candidate shares exact geometry.
Source60 never used in fitting/baking these fixtures."""
import bpy,json,time
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-north-vendor-fixtures-1954';Q=json.load(open(O/'cart-reserve60-public.json'));s=bpy.context.scene;c=s.camera
coll1=bpy.data.collections['1955 magenta shade visual fixture'];coll2=bpy.data.collections['1956 source-bounded lit vendor cabinets'];a=json.load(open(O/'magenta-canopy-render-public.json'))['movedAnonymousActors'];b=json.load(open(O/'yellow-cabinet-render-public.json'))['relocatedSyntheticActors'];moves=[*a,*b]
# If an actor was moved twice, restore earliest and latest locations correctly.
first={};last={}
for v in moves:first.setdefault(v['name'],v['oldLocation']);last[v['name']]=v['newLocation']
def w(p):return Vector((p[0],-p[2],p[1]))
c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];s.render.resolution_percentage=100;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;c.data.lens=36*Q['F']/Q['W'];s.render.use_border=s.render.use_crop_to_border=True;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False
box=(314,322,370,365);x0,y0,x1,y1=box;s.render.border_min_x=x0/840;s.render.border_max_x=x1/840;s.render.border_min_y=1-y1/600;s.render.border_max_y=1-y0/600
rep={'sourceCrop':box,'limits':'Actual same-camera raw crop, source-only defined umbrella/cabinet context. Source60 excluded from fixture fitting/baking, dynamic crowd differences remain. Synthetic moved actor baseline restored.','views':[]}
for label,hide,hide2,pos in [('baseline',True,True,first),('canopy',False,True,dict((v['name'],v['newLocation'])for v in a)),('all',False,False,last)]:
 coll1.hide_render=hide;coll2.hide_render=hide2
 # When candidate canopy only, reset cabinet-only moved actors to pre-cabinet positions.
 if label=='canopy':
  for z in b:
   if z['name']not in pos:pos[z['name']]=z['oldLocation']
 for name,loc in pos.items():bpy.data.objects[name].location=loc
 bpy.context.view_layer.update();s.render.filepath=str(O/f'source60-fixtures-{label}.png');t=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':label,'seconds':time.time()-t});(O/'source60-fixtures-render-public.json').write_text(json.dumps(rep,indent=2))
