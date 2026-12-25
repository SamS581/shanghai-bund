"""The partial atlas-only actual render exposes the generic HSBC fallback
wall in front of the real colonnade (and extruding at the edge). Keep the
mapped rear support/context; recess only its front outer shell behind the
authored facade plus measured column axes. No other building edited."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-native-day-838';r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));C=np.array(r['centerXZ']);a=np.deg2rad(r['eastNormalAngleDeg']);O=Vector((C[0],-C[1],0));E=Vector((np.cos(a),-np.sin(a),0));N=Vector((np.sin(a),np.cos(a),0))
o=bpy.data.objects.get('solid building 178407325');assert o and o.type=='MESH';M=o.matrix_world.copy();inv=M.inverted();V=[M@v.co for v in o.data.vertices];e=np.array([(v-O).dot(E) for v in V]);n=np.array([(v-O).dot(N) for v in V]);eMax=float(e.max());eMin=float(e.min());assert eMin<-7,(eMin,eMax)
# The physical backed recess front is e=-2.25. Require generic support
# behind it by at least 12cm; avoid altering the original rear volume.
limit=-2.42
left=-41.85;right=43.35;nmin=float(n.min());nmax=float(n.max())
def nn(t):
 if t<-10.6 and nmin< -10.6:return -10.6+(t+10.6)*(left+10.6)/(nmin+10.6)
 if t>10.6 and nmax>10.6:return 10.6+(t-10.6)*(right-10.6)/(nmax-10.6)
 return t
front=0;along=0
for v,q,ee,na in zip(o.data.vertices,V,e,n):
 if ee>limit:front+=1;q=q+E*(limit-ee)
 new=nn(na)
 if abs(new-na)>.001:along+=1;q=q+N*(new-na)
 v.co=inv@q
o.data.update()
rep={'object':o.name,'oldEastBoundsM':[eMin,eMax],'newEastLimitM':limit,'oldAlongBoundsM':[nmin,nmax],'modeledAlongBoundsM':[left,right],'frontVerticesRecessed':front,'alongVerticesAdjusted':along,'limits':'Fix duplicate generic shell occlusion; retain mapped rear support, not a measured new rear wall. Actual render required.'};(d/'shell-847-report.json').write_text(json.dumps(rep,indent=2));print('847',rep,flush=True)
