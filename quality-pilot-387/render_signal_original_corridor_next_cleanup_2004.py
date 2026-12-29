"""Actual next-region corrected physical clearance and walking cameras.
Strict intended surface and forward clearance required before render.
Preserve existing original and selected global scenes."""
import bpy,numpy as np,json,sys,runpy,collections
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85)
runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_proxy_cleanup_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_next_refined_deck_2004.py'))['build']()
D=json.load(open(R/'original-corridor-refined-deck-private.json'));N=json.load(open(R/'original-corridor-next-refined-deck-private.json'));A=np.asarray(D['vertices']).reshape(-1,31,3);V=np.asarray(N['vertices']).reshape(-1,31,3);ss=np.linspace(N['stationStart'],N['stationEnd'],len(V));seam=float(np.max(np.linalg.norm(A[-1]-V[0],axis=1)));assert seam<.02
def verify():
 bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checked=0;okGround=0;eyeClear=0;other=collections.Counter()
 for vv in (A,V):
  for row in vv[::2]:
   for k in (8,12,16,20,24):
    p=Vector(row[k]);a=p+Vector((0,0,4));hit,l,n,ix,obj,m=s.ray_cast(deps,a,Vector((0,0,-1)),distance=8);checked+=1
    if hit and obj.name in ('2004 original corridor refined upper promenade paving','2004 next corridor corridor refined upper promenade paving') and abs(l.z-p.z)<.06:
     okGround+=1;pos=l+Vector((0,0,1.65));eyeClear+=int(all(not s.ray_cast(deps,pos,d,distance=.30)[0]for d in (Vector((1,0,0)),Vector((-1,0,0)),Vector((0,1,0)),Vector((0,-1,0)))))
    elif hit:other[obj.name]+=1
    else:other['no hit']+=1
 return dict(checked=checked,exactGround=okGround,eyeClear=eyeClear,otherTopObjects=dict(other),maximumSeamM=seam)
before=verify();cleanup=runpy.run_path(str(root/'build_signal_original_corridor_next_proxy_cleanup_2004.py'))['build']();after=verify();rec=dict(before=before,after=after,build=cleanup,limits='Identical actual ground and 30cm eye-clearance probes, joined geometric surface. Not full runtime pathfinding.');print(json.dumps(rec),flush=True);(R/'original-corridor-next-cleanup-clearance-private.json').write_text(json.dumps(rec,indent=2))
s.render.resolution_x=768;s.render.resolution_y=512;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();checks=[]
for i in (0,len(V)//2):
 p=Vector(V[i,15,:]);hit,l,n,ix,obj,m=s.ray_cast(deps,p+Vector((0,0,4)),Vector((0,0,-1)),distance=10);assert hit and obj.name in ('2004 original corridor refined upper promenade paving','2004 next corridor corridor refined upper promenade paving') and abs(l.z-p.z)<.06
 c.location=l+Vector((0,0,1.65));d=Vector(V[min(i+4,len(V)-1),15,:]-V[max(i-4,0),15,:]);d.z=0;d.normalize();hit0,l0,n,ix,ob,m=s.ray_cast(deps,c.location,d,distance=1.5);assert not hit0,(ss[i],ob.name if hit0 else '')
 d.z=-.035;c.rotation_euler=d.to_track_quat('-Z','Y').to_euler();c.data.lens=25
 s.render.filepath=str(R/f'original-corridor-next-cleanup-walk-{i}-actual-private.png');bpy.ops.render.render(write_still=True);checks.append(dict(row=i,station=float(ss[i]),groundObject=obj.name,eyeHeightM=1.65,forwardClearanceM=1.5))
(R/'original-corridor-next-cleanup-walk-steps-private.json').write_text(json.dumps(checks))
# New independent source cameras well inside the added section.
cs={q['row']:q for q in json.load(open(R/'original-corridor-next-reserve-cameras-private.json'))};s.render.resolution_x=900;s.render.resolution_y=450
for i in map(int,sys.argv[sys.argv.index('--')+1:]):
 q=cs[i];assert q['part']=='holdout';M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-next-cleanup-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
