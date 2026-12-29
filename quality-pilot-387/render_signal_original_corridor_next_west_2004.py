"""Actual independently reserved west-facing views for the adjacent regional
shoreline. Compare baseline and landward/architecture variants without saving
or editing a selected global scene. Each mode can run independently."""
import bpy,numpy as np,json,sys,runpy,collections
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
mode=sys.argv[sys.argv.index('--')+1];assert mode in ('prior','landward','canopies','joined','joined-tone','joined-shape')
def build(stem,*args):return runpy.run_path(str(root/f'build_signal_original_corridor_{stem}_2004.py'))['build'](*args)
for stem in ('refined_deck','landward','proxy_cleanup','next_refined_deck','next_proxy_cleanup'):build(stem)
if mode!='prior':
    audit=dict(landward=build('next_landward'))
    if mode in ('canopies','joined','joined-tone','joined-shape'):audit['canopies']=build('next_canopies_shape' if mode=='joined-shape' else 'next_canopies')
    if mode in ('joined','joined-tone','joined-shape'):
        audit['joined']=build('west_joined_relief');audit['left']=build('west_facade_left');audit['red']=build('west_red_facade');audit['trees']=build('landward_trees')
        if mode in ('joined-tone','joined-shape'):audit['benchTone']=build('bench_tone')
else:audit={}
D=json.load(open(R/'original-corridor-next-refined-deck-private.json'));V=np.asarray(D['vertices']).reshape(-1,31,3)
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=good=eye=0;bad=collections.Counter()
for row in V[::2]:
    for k in (8,12,16,20,24):
        p=Vector(row[k]);h,l,n,ix,obj,m=s.ray_cast(deps,p+Vector((0,0,4)),Vector((0,0,-1)),distance=8);checked+=1
        if h and obj.name in ('2004 next corridor corridor refined upper promenade paving','2004 original corridor refined upper promenade paving') and abs(l.z-p.z)<.06:
            good+=1;pos=l+Vector((0,0,1.65));eye+=int(all(not s.ray_cast(deps,pos,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))))
        else:bad[obj.name if h else 'no hit']+=1
audit['clearance']=dict(checked=checked,exactGround=good,eyeClear=eye,other=dict(bad))
(R/f'original-corridor-next-west-{mode}-audit-private.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit),flush=True)
cs={q['row']:q for q in json.load(open(R/'original-corridor-next-west-reserve-reference-cameras-private.json'))}
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
    q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900
    s.render.filepath=str(R/f'original-corridor-next-west-{mode}-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
