"""Re-use actual existing licensed scanned visitors. Add subtle, bounded idle
head/torso motion, preserve natural photographic skin/clothes, fixed feet,
and existing positions. Not a walk cycle or full skeleton rig."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def smooth(a,b,z):
 t=np.clip((z-a)/(b-a),0,1);return t*t*(3-2*t)
def build(indices=(0,2,4)):
 s=bpy.context.scene;bpy.context.view_layer.update();deps=bpy.context.evaluated_depsgraph_get();names=[f'2004 optional night source-density visitor {i:02}'for i in indices];picked={}
 for inst in deps.object_instances:
  if not inst.is_instance or not inst.parent or inst.parent.name not in names or inst.object.type!='MESH':continue
  name=inst.parent.name;assert name not in picked,(name,'more than one mesh in scan collection')
  picked[name]=(inst.object.original,inst.matrix_world.copy())
 assert len(picked)==len(names),(list(picked),names)
 out=[]
 for index,name in zip(indices,names):
  src,M=picked[name];obj=src.copy();obj.data=src.data.copy();obj.name=f'2004 subtle scan idle visitor {index:02}';obj.parent=None;s.collection.objects.link(obj);obj.matrix_world=M;obj.hide_render=False;obj.hide_viewport=False
  o=bpy.data.objects[name];o.hide_render=True;o.hide_viewport=True
  local=np.array([tuple(v.co)for v in obj.data.vertices],dtype=np.float32);V=np.array([tuple(M@v.co)for v in obj.data.vertices]);lo,hi=V.min(0),V.max(0);h=hi[2]-lo[2];z=(V[:,2]-lo[2])/h
  assert 1.25<h<2.2,(name,h)
  # Median of the head vertices gives a much safer pivot than whole body bounds.
  head=V[z>.87];neck=V[(z>.77)&(z<.85)];assert len(head)>5 and len(neck)>5
  c=np.r_[np.median(head[:,:2],0),np.median(neck[:,2])]
  base=obj.shape_key_add(name='Basis',from_mix=False);inv=M.inverted();w=smooth(.74,.87,z);keys={}
  def assign(label,A):
   key=obj.shape_key_add(name=label,from_mix=False)
   L=np.array([tuple(inv@Vector(p))for p in A],dtype=np.float32);L[z<.40]=local[z<.40];key.data.foreach_set('co',L.ravel())
   disp=np.linalg.norm(A-V,axis=1);assert np.max(disp[z<.40])<1e-7 and np.max(disp)<.075
   keys[label]=(key,float(disp.max()))
  for side,sign in [('Look left',1),('Look right',-1)]:
   t=np.deg2rad(10*sign)*w;A=V.copy();d=V[:,:2]-c[:2];A[:,0]=c[0]+np.cos(t)*d[:,0]-np.sin(t)*d[:,1];A[:,1]=c[1]+np.sin(t)*d[:,0]+np.cos(t)*d[:,1]
   assign(side,A)
  # Very small upper-torso expansion; scan clothes and UVs remain unchanged.
  chest=V[(z>.50)&(z<.74)];center=np.median(chest[:,:2],0);g=smooth(.40,.56,z)*(1-smooth(.70,.85,z));A=V.copy();A[:,:2]+=(V[:,:2]-center)*(.012*g[:,None]);assign('Breathing',A)
  times=[1,36,82,132,180,228,288];phase=(index*3)%11
  patterns={'Look left':[0,.3,1,.1,0,0,0],'Look right':[0,0,0,0,.4,.8,0],'Breathing':[.2,.9,.15,.65,.25,.85,.2]}
  for label,(key,_) in keys.items():
   for k,(frame,value) in enumerate(zip(times,patterns[label])):
    key.value=value;key.keyframe_insert(data_path='value',frame=frame+phase if k not in (0,len(times)-1) else frame)
  out.append(dict(index=index,name=obj.name,sourceObject=src.name,worldHeightM=float(h),vertices=len(V),maxDisplacementsM={k:v[1]for k,v in keys.items()},fixedLowerBody=True))
 s.render.fps=24;s.frame_start=1;s.frame_end=288;s.frame_set(1);bpy.context.view_layer.update()
 return dict(actors=out,frameStart=1,frameEnd=288,limits='Bounded idle motion in existing licensed static scans. Not motion capture, no walk, hands/feet fixed; positions unchanged.')
