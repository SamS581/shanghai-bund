"""Actual raycast test for misleading foreground mass in ring aerial.
Measure which shared-scene objects block the modeled ring from the
approximate 2023 camera, without editing prior selected assets."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_ring_open_aperture_1530.py').read_text()
exec(compile(src.split("cases=['aerial-day'")[0],'ring_for_occlusion','exec'))
bpy.data.objects['measured pearlLandmark'].hide_render=True
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();C=world(fit['cameraCandidateXYZ']);count={};detail=[]
for t in np.linspace(0,2*np.pi,361)[:-1]:
 for rad in [R0-3.5,R0,R0+3.5]:
  Q=world([cx+rad*math.cos(t),Y+.025,cz+rad*math.sin(t)]);u=Q-C;L=u.length;u.normalize();a=C.copy()
  found=None
  for k in range(30):
   success,pt,no,fi,ob,_=s.ray_cast(dg,a,u,distance=max(0.05,(Q-a).length+1.5))
   if not success:break
   if ob.hide_render:a=pt+u*.035;continue
   found=(pt,fi,ob);break
  if found is None:label='no_hit'
  else:
   pt,fi,ob=found
   # Near ring target or other elements of same model vs misleading mass.
   label=ob.name
   if label.startswith('1525 actual mapped ring'):label='ring_or_ring_connector'
   elif L-(pt-C).length<.25:label='target_neighborhood'
   else:detail.append({'thetaDeg':float(t*180/math.pi),'radius':float(rad),'object':ob.name,'face':int(fi),'worldXYZ':[float(pt.x),float(pt.z),float(-pt.y)],'distanceBeforeRingM':float(L-(pt-C).length),'dimensionsBlender':list(ob.dimensions),'locationBlender':list(ob.location)})
  count[label]=count.get(label,0)+1
rep={'samples':1080,'actualSceneRaycast':True,'firstVisibleObjectCounts':count,'candidateAerialCameraWorldM':fit['cameraCandidateXYZ'],'hiddenLegacyPearlShell':True,'limits':'Shape-fitted approximate camera, target ring points not proof real line-of-sight. Wrong generic building heights are candidates for correction, no deletion performed.'}
qdir.joinpath('ring-occlusion-1533-public.json').write_text(json.dumps(rep,indent=2));qdir.joinpath('ring-occlusion-hits-1533-private.json').write_text(json.dumps(detail,indent=2));print(rep,flush=True)
