"""Synchronize exact optional anonymous visitor placement across day/night.
Uses existing linked licensed scan collections, never embeds a photographed person.
No static crowd enabled by default or dynamic collision claim.
"""
import bpy,json,numpy as np,time,sys,hashlib
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-forward-optional-crowd-modes-1926';O.mkdir(exist_ok=True);mode=sys.argv[-1];assert mode in ('day','night')
R=json.load(open(J/'signal-forward-anonymous-crowd-1915/crowd-render-public.json'));s=bpy.context.scene;c=s.camera;coll=bpy.data.collections.new('1916 Optional anonymous forward promenade visitors');s.collection.children.link(coll)
for q in R['placements']:
 ref=bpy.data.collections.get(q['asset']);assert ref is not None,q['asset'];assert bpy.data.objects.get(q['object'])is None
 ob=bpy.data.objects.new(q['object'],None);ob.instance_type='COLLECTION';ob.instance_collection=ref;coll.objects.link(ob);ob.location=q['location'];ob.rotation_euler=q['rotation'];ob.scale=q['scale'];ob.hide_render=False
bpy.context.view_layer.update();rep={'mode':mode,'limits':'Exact optional static visitor transforms reused from selected dusk visual candidate; linked existing scans, no dynamic pathfinding or individual person identity.','placements':[]}
for q in R['placements']:
 o=bpy.data.objects[q['object']];v=lambda x:[float(y)for y in x];assert np.max(abs(np.array(o.location)-q['location']))<1e-5
 rep['placements'].append({'object':o.name,'asset':o.instance_collection.name,'location':v(o.location),'rotation':v(o.rotation_euler),'scale':v(o.scale),'matrixSHA256':hashlib.sha256(np.asarray(o.matrix_world,dtype='<f4').tobytes()).hexdigest()})
def w(p):return Vector((p[0],-p[2],p[1]))
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,k,no,ix=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@k).z);C=np.array([xz[0],gy+1.65,xz[1]]);target=C+np.array([.57*25,.65,.82*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.lens=36*620/1050;c.data.shift_x=c.data.shift_y=0;s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=800;s.render.resolution_y=500;s.render.resolution_percentage=100;s.cycles.samples=24;s.cycles.adaptive_threshold=.14
s.render.filepath=str(O/f'{mode}-optional-crowd.png');now=time.time();bpy.ops.render.render(write_still=True);rep['actualSeconds']=time.time()-now;coll.hide_render=True;bpy.context.view_layer.update();rep['optionalHiddenDefault']=True;(O/f'{mode}-crowd-sync-public.json').write_text(json.dumps(rep,indent=2));bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/f'signal-{mode}-optional-crowd-1926.blend'))
