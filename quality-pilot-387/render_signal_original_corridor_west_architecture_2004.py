"""Actual west-facing measured facade or inferred source cluster tree
comparison. Scoped cleanup is fixed baseline. Distinct feature families
can be evaluated before combination."""
import bpy,numpy as np,json,sys,runpy
from pathlib import Path
from mathutils import Vector,Matrix
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';root=Path.cwd()/'quality-pilot-387';B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);s=bpy.context.scene;c=s.camera;s.frame_set(85);mode=sys.argv[sys.argv.index('--')+1];assert mode in ('facade','trees','combined','relief','red','prior')
runpy.run_path(str(root/'build_signal_original_corridor_refined_deck_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_landward_2004.py'))['build']();runpy.run_path(str(root/'build_signal_original_corridor_proxy_cleanup_2004.py'))['build']()
res={}
if mode in ('facade','combined','relief','red'):
 res['main']=runpy.run_path(str(root/('build_signal_original_corridor_west_facade_relief_2004.py' if mode in ('relief','red') else 'build_signal_original_corridor_west_facade_2004.py')))['build']()
 res['left']=runpy.run_path(str(root/'build_signal_original_corridor_west_facade_left_2004.py'))['build']()
if mode in ('trees','combined','relief','red'):res['trees']=runpy.run_path(str(root/'build_signal_original_corridor_landward_trees_2004.py'))['build']()
if mode=='red':res['red']=runpy.run_path(str(root/'build_signal_original_corridor_west_red_facade_2004.py'))['build']()
(R/f'original-corridor-west-{mode}-build-audit-private.json').write_text(json.dumps(res,indent=2));print(json.dumps(res),flush=True)
cs={q['row']:q for q in json.load(open(R/'original-corridor-west-reserve-reference-cameras-private.json'))}
s.render.resolution_x=900;s.render.resolution_y=450;s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.09;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_persistent_data=False
# Visibility audit on source-supported plane points (geometric ray, not alpha).
def visibility(q):
 from collections import Counter
 c0=B@np.asarray(q['cameraLocalM']);A=np.asarray(q['cameraFrame']);deps=bpy.context.evaluated_depsgraph_get();counts=Counter();visible=0;total=0
 for variant in ('','-left'):
  D=json.load(open(R/f'original-corridor-west-facade{variant}-tiles-private.json'));o=np.asarray(D['center']);t=np.asarray(D['tangent']);loz,hiz=D['height']
  for tile in D['tiles']:
   k=tile['tile'];name=f'original-corridor-west-facade{variant}-tile-{k}-mask-private.png';im=bpy.data.images.get(name)
   if im is None:continue
   w,h=im.size;a=np.asarray(im.pixels[:],float).reshape(h,w,4)[...,0];lo,hi=tile['along']
   for y in range(10,h-10,max(12,h//17)):
    for x in range(10,w-10,max(14,w//27)):
     if a[y,x]<.6:continue
     xy=o+(lo+(hi-lo)*(x+.5)/w)*t;target=np.r_[xy,loz+(hiz-loz)*(y+.5)/h];v=A@(B.T@target-np.asarray(q['cameraLocalM']))
     if v[2]<=.3:continue
     uv=np.asarray(q['principal'])+q['focalPx']*v[:2]/v[2]
     if not (0<=uv[0]<900 and 0<=uv[1]<450):continue
     ray=target-c0;dist=np.linalg.norm(ray);ray/=dist;hit,l,n,ix,obj,m=s.ray_cast(deps,Vector(c0),Vector(ray),distance=dist+.15);total+=1
     if hit and obj.name.startswith('2004 original recovered physical west'):visible+=1
     else:counts[obj.name if hit else 'no actual hit']+=1
 return dict(totalSupportedInFrame=total,earlyNewSurfaceHits=visible,otherHits=dict(counts))
vis={}
for i in map(int,sys.argv[sys.argv.index('--')+2:]):
 q=cs[i];assert q['part']=='holdout';
 if mode in ('facade','combined'):
  vis[str(i)]=visibility(q);print('visibility',i,vis[str(i)],flush=True);(R/f'original-corridor-west-{mode}-visibility-private.json').write_text(json.dumps(vis,indent=2))
 M=np.asarray(q['cameraFrame']);c.location=Vector(B@np.asarray(q['cameraLocalM']));c.rotation_euler=Matrix(B@M.T@np.diag([1,-1,-1])).to_euler();c.data.lens=36*q['focalPx']/900;s.render.filepath=str(R/f'original-corridor-west-{mode}-{i}-actual-private.png');bpy.ops.render.render(write_still=True)
