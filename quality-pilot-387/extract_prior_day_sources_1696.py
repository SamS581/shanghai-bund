"""Recover already authorized, packed private daytime source photos and
exact calibrated projection constants from the prior physical 959 project.
Do not publish photo pixels. Old depth/identity maps deliberately not reused:
current compact physical geometry differs and needs new visibility raster.
"""
import bpy,json,re,numpy as np
from pathlib import Path
P=Path.cwd()/'quality-pilot-387';J=P/'journey-expansion-1493';O=J/'signal-native-day-1696';O.mkdir(exist_ok=True)
with bpy.data.libraries.load(str(P/'quality-pilot-959-composed-WIP.blend'),link=False) as(a,b):b.node_groups=[n for n in a.node_groups if n in ('403 exact source visibility north-day-472','403 exact source visibility day')]
def upstream(inp):return inp.links[0].from_node
def param(n):return next(float(x.default_value)for x in n.inputs[:2] if not x.is_linked)
def vector(n):return next(np.array(q.default_value,dtype=float)for q in n.inputs[:2]if not q.is_linked)
rows=[]
for g in b.node_groups:
 for node in g.nodes:
  if node.type!='TEX_IMAGE' or not node.image:continue
  im=node.image
  if not(re.match(r'north-day-\d\.png$',im.name) or im.name in ('day-north-color.png','day-2-color.png','day-color.png')):continue
  # Traverse UV graph: multiply by normalized focal, add principal point;
  # vertical coordinate stored in image/down convention then v=1-y.
  uv=upstream(node.inputs['Vector']);ax=upstream(uv.inputs['X']);vy=upstream(uv.inputs['Y']);ay=upstream(vy.inputs[1]);mx=next(upstream(q)for q in ax.inputs[:2]if q.is_linked);my=next(upstream(q)for q in ay.inputs[:2]if q.is_linked);dx=next(upstream(q)for q in mx.inputs[:2]if q.is_linked);dy=next(upstream(q)for q in my.inputs[:2]if q.is_linked)
  right=upstream(dx.inputs[0]);down=upstream(dy.inputs[0]);de=upstream(dx.inputs[1]);forward=next(upstream(q)for q in de.inputs[:2]if q.is_linked) if de.type=='MATH' else de
  sub=upstream(right.inputs[0]);C=vector(sub);R=vector(right);D=vector(down);F=vector(forward);W,H=map(int,im.size)
   # source images already alpha-masked in prior calibration.
  assert im.packed_file and len(im.packed_file.data)>100
  name=im.name.removesuffix('.png')
  (O/(name+'-source-private.png')).write_bytes(im.packed_file.data)
  row={'name':name,'legacyImage':im.name,'W':W,'H':H,'centerBlender':C.tolist(),'rightBlender':R.tolist(),'downBlender':D.tolist(),'forwardBlender':F.tolist(),'fx':param(mx)*W,'fy':param(my)*H,'cx':param(ax)*W,'cy':param(ay)*H}
  # CP654 corrected the six north-day source camera heights from
  # source-only geometry; use exact corrected calibration instead of old
  # projection constants. Preserve original intrinsics.
  if name.startswith('north-day-'):
   i=name.rsplit('-',1)[1];z=json.load(open(P/'day-train-pose-1140/source-poses-1140-private.json'))[i]
   def B(v):return [float(v[0]),-float(v[2]),float(v[1])]
   K=z['Knormalized'];row.update({'centerBlender':B(z['C']),'rightBlender':B(z['R'][0]),'downBlender':B(z['R'][1]),'forwardBlender':B(z['R'][2]),'fx':K[0]*W,'fy':K[1]*H,'cx':K[2]*W,'cy':K[3]*H,'pose':'CP654 qualified corrected source geometry'})
  rows.append(row)
r={'rows':rows,'limits':'Exact previously fitted day projection camera constants and packed photo inputs recovered from authorized older WIP. Prior depth/ID masks not reused with newer physical geometry. Original positions and exposure calibration remain approximate.'};(O/'day-source-camera-private.json').write_text(json.dumps(r,indent=2));print('source count',len(rows),[(r['name'],r['W'],r['H'],r['fx'],r['fy'],r['cx'],r['cy'])for r in rows])
