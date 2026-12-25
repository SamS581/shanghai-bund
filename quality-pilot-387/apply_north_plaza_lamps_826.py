"""Three actual triangulated terrace lamp centers. Physical pole and lens
profile inferred from training appearance; light power is estimated and
subject to visual tests, not measured photometry."""
import bpy,json,math,numpy as np
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/north-plaza-817';rows=json.load(open(p/'lamps-825-private.json'));D=json.load(open(p/'scene-819-public.json'));floor=D['deckY']
def mat(name,col,rough,metal=0):
 m=bpy.data.materials.new('826 '+name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
metal=mat('dark patina pole',(.075,.08,.072),.43,.56);lens=mat('physical warm white lamp lens',(.75,.70,.59),.32);bs=lens.node_tree.nodes.get('Principled BSDF');bs.inputs['Emission Color'].default_value=(1.,.86,.64,1);v=lens.node_tree.nodes.new('ShaderNodeValue');v.name='826 mode lamp emission';v.outputs[0].default_value=0.;lens.node_tree.links.new(v.outputs[0],bs.inputs['Emission Strength'])
def cyl(name,x,z,y0,y1,r0,r1,ma):
 bpy.ops.mesh.primitive_cone_add(vertices=24,radius1=r0,radius2=r1,depth=y1-y0,location=(x,-z,(y1+y0)/2));o=bpy.context.object;o.name='826 '+name;o.data.materials.append(ma)
 for f in o.data.polygons:f.use_smooth=True
for i,q in enumerate(rows):
 x,y,z=q['worldM'];assert y-floor>3.
 cyl('lamp %d tapered shaft'%i,x,z,floor,y-.30,.096,.043,metal)
 cyl('lamp %d stone base sleeve'%i,x,z,floor,floor+.34,.18,.115,metal)
 cyl('lamp %d lantern lower collar'%i,x,z,y-.30,y-.15,.115,.19,metal)
 cyl('lamp %d luminous body'%i,x,z,y-.15,y+.15,.19,.16,lens)
 cyl('lamp %d dark cap'%i,x,z,y+.15,y+.23,.19,.11,metal)
 la=bpy.data.lights.new('826 terrace measured-head inferred-power '+str(i),'AREA');la.shape='DISK';la.size=.45;la.energy=0.;la.color=(1.,.83,.58);la['dusk']=135.;la['night']=240.;o=bpy.data.objects.new(la.name,la);o.location=(x,-z,y-.16);bpy.context.collection.objects.link(o)
rep={'triangulatedLampHeads':len(rows),'trainingFitMedianPx':[q['fitMedianPx'] for q in rows],'reservedVisibleErrorsPx':[q['reservedErrorPx'] for q in rows if q['reservedErrorPx'] is not None],'towerRelativeDeckHeightM':[q['worldM'][1]-floor for q in rows],'limits':'Three actual lamp head centers triangulated. Pole and lamp housing geometry inferred; estimated luminaire power is not calibrated to real world lux. On-route visual check required.'};(p/'lamps-826-public.json').write_text(json.dumps(rep,indent=2));print('826',rep,flush=True)
