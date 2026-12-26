"""Recover already authorized, packed private nighttime source photos and
exact calibrated projection constants from the prior physical 959 project.
Do not publish photo pixels. Old depth/identity maps deliberately not reused:
current compact physical geometry differs and needs new visibility raster.
"""
import bpy,json,re,numpy as np
from pathlib import Path
P=Path.cwd()/'quality-pilot-387';J=P/'journey-expansion-1493';O=J/'signal-native-night-1695';O.mkdir(exist_ok=True)
with bpy.data.libraries.load(str(P/'quality-pilot-959-composed-WIP.blend'),link=False) as(a,b):b.node_groups=[n for n in a.node_groups if n=='403 exact source visibility night-private-453']
g=b.node_groups[0]
def upstream(inp):return inp.links[0].from_node
def param(n):return next(float(x.default_value)for x in n.inputs[:2] if not x.is_linked)
def vector(n):return next(np.array(q.default_value,dtype=float)for q in n.inputs[:2]if not q.is_linked)
rows=[]
for node in g.nodes:
 if node.type!='TEX_IMAGE' or not node.image:continue
 im=node.image
 if not(im.name=='night-color.png' or re.match(r'owner-night-\d\d\.png$',im.name)):continue
 # Traverse UV graph: multiply by normalized focal, add principal point;
 # vertical coordinate stored in image/down convention then v=1-y.
 uv=upstream(node.inputs['Vector']);ax=upstream(uv.inputs['X']);vy=upstream(uv.inputs['Y']);ay=upstream(vy.inputs[1]);mx=next(upstream(q)for q in ax.inputs[:2]if q.is_linked);my=next(upstream(q)for q in ay.inputs[:2]if q.is_linked);dx=next(upstream(q)for q in mx.inputs[:2]if q.is_linked);dy=next(upstream(q)for q in my.inputs[:2]if q.is_linked)
 right=upstream(dx.inputs[0]);down=upstream(dy.inputs[0]);de=upstream(dx.inputs[1]);forward=next(upstream(q)for q in de.inputs[:2]if q.is_linked) if de.type=='MATH' else de
 sub=upstream(right.inputs[0]);C=vector(sub);R=vector(right);D=vector(down);F=vector(forward);W,H=map(int,im.size)
  # source images already alpha-masked in prior calibration.
 assert im.packed_file and len(im.packed_file.data)>100
 name='night-public-reference-00' if im.name=='night-color.png' else im.name.removesuffix('.png')
 (O/(name+'-source-private.png')).write_bytes(im.packed_file.data)
 row={'name':name,'legacyImage':im.name,'W':W,'H':H,'centerBlender':C.tolist(),'rightBlender':R.tolist(),'downBlender':D.tolist(),'forwardBlender':F.tolist(),'fx':param(mx)*W,'fy':param(my)*H,'cx':param(ax)*W,'cy':param(ay)*H}
 rows.append(row)
r={'rows':rows,'limits':'Exact previously fitted night projection camera constants and packed photo inputs recovered from authorized older WIP. Prior depth/ID masks not reused with newer physical geometry. Original positions and exposure calibration remain approximate.'};(O/'night-source-camera-private.json').write_text(json.dumps(r,indent=2));print('source count',len(rows),[(r['name'],r['W'],r['H'],r['fx'],r['fy'],r['cx'],r['cy'])for r in rows])
