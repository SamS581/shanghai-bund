"""Diagnose nearly zero-light lower terrain, independent of material estimation.
Actual camera first hits, normals, hemisphere obstruction and world/light setup.
No edits to geometry or lighting."""
import bpy,numpy as np,math,json
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-lower-dark-audit-1725';O.mkdir(exist_ok=True);s=bpy.context.scene;dg=bpy.context.evaluated_depsgraph_get();q=next(z for z in json.load(open(J/'signal-local-ground-audit-1715/near-ground-audit-public.json'))['cameraDiagnostics']if z['name']=='mapped-footway');C=np.array(q['xyz']);T=np.array([170.,-1.8,497.]);F=T-C;F/=np.linalg.norm(F);R=np.cross(F,[0,1,0]);R/=np.linalg.norm(R);U=np.cross(R,F)
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def local(v):return [float(v[0]),float(v[2]),-float(v[1])]
def ray(o,d,dist=1000):
 h,p,n,i,ob,M=s.ray_cast(dg,o,d.normalized(),distance=dist)
 if not h:return None
 mt=None
 if ob.type=='MESH' and 0<=i<len(ob.data.polygons)and len(ob.data.materials):mt=ob.data.materials[ob.data.polygons[i].material_index].name
 return {'object':ob.name,'distance':float((p-o).length),'position':local(p),'normal':local(n),'face':int(i),'material':mt,'visibleCamera':ob.visible_camera,'visibleShadow':ob.visible_shadow}
lights=[]
for o in s.objects:
 if o.type=='LIGHT'and not o.hide_render:
  L=o.data;lights.append({'name':o.name,'type':L.type,'energy':L.energy,'xyz':local(o.location),'direction':local(o.rotation_euler.to_quaternion()@Vector((0,0,-1))) if L.type in('SUN','SPOT','AREA')else None,'visibleShadow':o.visible_shadow})
world=[];wln=[]
for n in s.world.node_tree.nodes:
 row={'name':n.name,'type':n.type,'inputs':{}}
 for k in n.inputs:
  if k.is_linked:row['inputs'][k.name]={'links':[x.from_node.name+':'+x.from_socket.name for x in k.links]}
  elif hasattr(k,'default_value'):
   try:row['inputs'][k.name]=float(k.default_value)
   except:
    try:row['inputs'][k.name]=list(k.default_value)
    except:pass
 world.append(row)
rep={'cameraXYZ':C.tolist(),'lightObjects':lights,'world':world,'rows':[]}
pixels={'black-left':[125,355],'black-middle':[350,380],'black-right':[610,354],'lit-paving-left':[160,500],'lit-paving-middle':[500,500],'transition-left':[60,440],'transition-middle':[360,425]}
for label,uv in pixels.items():
 px,py=uv;D=F+R*((px/800-.5)*36/30)+U*((.5-py/533)*36/30*533/800);h=ray(w(C),w(D))
 if not h:continue
 p=w(h['position']);rays=[]
 for tilt in (0,25,55,78):
  for az in (range(0,360,45) if tilt else [0]):
   d=Vector((math.sin(math.radians(tilt))*math.cos(math.radians(az)),math.sin(math.radians(tilt))*math.sin(math.radians(az)),math.cos(math.radians(tilt))))
   x=ray(p+Vector((0,0,.03)),d,80);rays.append({'tilt':tilt,'azimuth':az,'hit':x})
 sun=[]
 for o in s.objects:
  if o.type=='LIGHT' and o.data.type=='SUN'and not o.hide_render:
   d=-(o.rotation_euler.to_quaternion()@Vector((0,0,-1)));sun.append({'light':o.name,'occluder':ray(p+Vector((0,0,.03)),d,300)})
 rep['rows'].append({'label':label,'pixel':uv,'firstHit':h,'upClear':sum(a['hit']is None for a in rays),'upTotal':len(rays),'rays':rays,'sun':sun})
(O/'lower-dark-audit-private.json').write_text(json.dumps(rep,indent=2));compact={k:v for k,v in rep.items()if k!='rows'};compact['rows']=[{k:v for k,v in r.items()if k!='rays'}|{'occluderHistogram':dict(__import__('collections').Counter(a['hit']['object'] if a['hit'] else 'clear' for a in r['rays']))}for r in rep['rows']];(O/'lower-dark-audit-public.json').write_text(json.dumps(compact,indent=2));print(json.dumps(compact,indent=2))
