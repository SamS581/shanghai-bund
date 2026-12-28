"""Fixed exact rendered-camera architecture mask. Only model surface
identity and near-pavement rays, not source-camera brightness claims."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector,Euler
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';D=json.loads((R/'nearby-night-exact-dusk-camera-0-prior-camera-private.json').read_text());s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();c=Vector(D['cameraXYZ']);M=Euler(D['rotation']).to_matrix();f=D['lensMm']*330/36
facade=[];floor=[];other=[];surface=[]
for y in range(55,230,2):
 for x in range(0,330,2):
  if y<150 and x>145:continue
  if y>=150 and x>190:continue
  direction=(M@Vector(((x+.5-165)/f,-(y+.5-124)/f,-1))).normalized();hit,l,n,ix,o,ma=s.ray_cast(deps,c,direction,distance=2500)
  if not hit:continue
  name=o.name.lower()
  if name.startswith('1651 asia and club licensed reference geometry') and abs(n.z)<.75:
   facade.append([x,y]);surface.append({'uv':[x,y],'xyz':list(l),'normal':list(n),'face':int(ix)})
  elif n.z>.75 and ('deck' in name or 'paving' in name or 'upper path' in name or 'terrain' in name) and (l-c).length<20:floor.append([x,y])
  elif (l-c).length<40 and 'tree' in name:other.append([x,y])
np.savez_compressed(R/'asia-club-wash-visible-pixels-private.npz',facade=np.array(facade),floor=np.array(floor),foliage=np.array(other))
(R/'asia-club-wash-visible-surface-private.json').write_text(json.dumps(surface,indent=2))
(R/'asia-club-wash-visible-pixels-public.json').write_text(json.dumps({'limits':'Actual rendered-camera target facade and nearby ground ray mask; not exact nighttime source image calibration.','facadeSamples':len(facade),'pavementSamples':len(floor),'foliageSamples':len(other)},indent=2));print('fixed mask',len(facade),len(floor),len(other),flush=True)
