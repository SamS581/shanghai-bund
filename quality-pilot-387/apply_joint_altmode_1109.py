"""Shared physical corrected north envelopes for day/night candidate, with
exact corrected public-training daytime depth/ID and source alpha. Same geometry
as dusk 1093; preserve separate old night appearance to isolate geometry.
All modes must pass actual tests before selection."""
import bpy,json,numpy as np,re
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016';d=p/'active-day-1104/joint-day-1108';G=json.load(open(p/'joint-bank-1091/geometry-1091-private.json'));rows=[]
for q in G.values():
 o=bpy.data.objects[q['object']];W=np.asarray(q['V']);assert len(W)==len(o.data.vertices);new=np.array([o.matrix_world.inverted()@Vector(a) for a in W[:,[0,2,1]]*[1,-1,1]],dtype='f4');rows.append((o,new))
g=bpy.data.node_groups['403 exact source visibility north-day-472'];tex=[]
for n in g.nodes:
 if n.type!='TEX_IMAGE' or not n.image:continue
 m=re.fullmatch(r'north-day-(\d+)(?:-(depth|id))?\.png',n.image.name)
 if not m:continue
 typ=m[2] or 'rgba-private';new=bpy.data.images.load(str(d/f'north-day-{m[1]}-1108-{typ}.png'),check_existing=True)
 if m[2]:new.colorspace_settings.name='Non-Color'
 tex.append((n,n.image,new))
assert len(tex)==18,len(tex)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 if mode in ('day','night'):
  for o,new in rows:o.data.vertices.foreach_set('co',new.ravel());o.data.update()
 for n,old,new in tex:n.image=new if mode=='day' else old
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1109-public.json').write_text(json.dumps({'correctedSharedGeometryObjects':len(rows),'daySourceTextures':len(tex),'mode':'day/night geometry, day-only source visibility update','limits':'Same corrected modeled envelopes at all times. Night appearance remains original inferred. No exact independent night photo for north bank asserted.'},indent=2));print('1109 all-mode corrected geometry',len(rows),'day maps',len(tex),flush=True)
