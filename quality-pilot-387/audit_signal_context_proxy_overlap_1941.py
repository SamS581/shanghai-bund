import bpy,numpy as np,json
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-recovered-historic-context-1939';R=json.load(open(A/'export-historic-context-public.json'))
P=J/'signal-night-heritage-material-1936/signal-night-heritage-material-trial-1936.blend'
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(P),link=False)as(f,b):
 b.objects=['1651 mapped city proxy context']
ob=b.objects[0];bpy.context.scene.collection.objects.link(ob)
def xyz(v):return np.array([v.x,v.z,-v.y])
def inside_pad(points,poly,pad=.30):
 P=np.asarray(poly,float);z=np.zeros(len(points),bool);d=np.full(len(points),np.inf)
 for a,b in zip(P,np.roll(P,-1,axis=0)):
  v=b-a;T=points-a;h=np.clip((T@v)/(v@v),0,1);d=np.minimum(d,np.linalg.norm(T-h[:,None]*v,axis=1))
  # Crossing on xz plane.
  test=(a[1]>points[:,1])!=(b[1]>points[:,1]);vx=(b[0]-a[0])*(points[:,1]-a[1])/(b[1]-a[1]+1e-30)+a[0];z^=test&(points[:,0]<vx)
 return z|(d<=pad)

V=np.asarray([xyz(ob.matrix_world@v.co)for v in ob.data.vertices]);P=np.asarray([V[list(f.vertices)].mean(0)[[0,2]]for f in ob.data.polygons]);drop=np.zeros(len(P),bool);removed={}
for k,q in R['groups'].items():
 m=inside_pad(P,q['originalProxyFootprintXZ'],.35);removed[k]=int((m&~drop).sum());drop|=m
r={'mode':'same shared current proxy mesh','oldFaces':len(P),'dropFaces':int(drop.sum()),'byMappedId':removed}
(A/'proxy-overlap-preflight-public.json').write_text(json.dumps(r,indent=2));print(r)
