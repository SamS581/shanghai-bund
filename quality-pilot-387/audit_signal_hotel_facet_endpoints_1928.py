import bpy,json,numpy as np
from pathlib import Path
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-hotel-renderable-shell-1928';R=json.load(open(J/'signal-hotel-window-relief-1923/hotel-relief-plan-public.json'));P=np.asarray(R['wallCentreXZ']);t=np.asarray(R['alongXZ']);n=np.asarray(R['facingXZ'])
def uv(v):
 p=np.array([v.x,-v.y]);return [float((p-P)@t),float(v.z),float((p-P)@n)]
rep=[]
for o in bpy.context.scene.objects:
 if o.type=='MESH'and o.name.startswith('1760 fixed supported hotel wall'):
  q=[uv(o.matrix_world@v.co)for v in o.data.vertices];rep.append({'name':o.name,'vertices':q,'render':not o.hide_render})
(O/'hotel-facet-endpoints-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
