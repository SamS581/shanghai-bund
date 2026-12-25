"""Native-photo-informed physical crown pane and mullion detailing. The
1001 raw photo atlas leaked sky and is rejected. Use actual observed
scalloped arch structure to model thicker ribs, individual vertical
mullions, muted glass and plinths. Dimensions beyond 983 profile inferred;
no source image projected on an unverified surface."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/south-finance-981';r=json.load(open(p/'crown-profile-983-public.json'));C=np.array(r['crownCenterXZ']);A=np.array(r['frontAxisXZ']);B=np.array(r['inwardAxisXZ']);prof=[(r['bodyRoofY'],r['profile'][0]['radius'])]+[(q['y'],q['radius']) for q in r['profile']]+[(r['bulbY']-.5,.8),(r['bulbY']+.5,.55)]
glass=bpy.data.materials['985 grey blue crown glazing'];g=glass.node_tree.nodes.get('Principled BSDF');g.inputs['Base Color'].default_value=(.16,.235,.225,1);g.inputs['Roughness'].default_value=.42;g.inputs['Metallic'].default_value=.19
old=bpy.data.materials['985 scalloped pale metal'];dark=old.copy();dark.name='1002 dark bronze mullions';bs=dark.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.075,.10,.095,1);bs.inputs['Roughness'].default_value=.46;bs.inputs['Metallic'].default_value=.34
trim=old.copy();trim.name='1002 subtle stone edge trim';bs=trim.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.29,.31,.29,1);bs.inputs['Roughness'].default_value=.52
arcs=[]
for o in bpy.data.objects:
 if o.name.startswith('985 crown scallop ') and o.type=='CURVE':
  # Original thin lines invisible at the target range. Dark actual glass
  # separators in source are visibly more substantial.
  o.data.bevel_depth=.27;o.data.materials[0]=dark;arcs.append(o.name)
new=[]
def xyz(y,phi,dr=.14):
 rad=float(np.interp(y,[q[0] for q in prof],[q[1] for q in prof]))+dr
 c=math.copysign(abs(math.cos(phi))**.66,math.cos(phi));s=math.copysign(abs(math.sin(phi))**.66,math.sin(phi));q=C+rad*(c*A+s*B);return (float(q[0]),float(-q[1]),float(y))
def curve(name,pts,material,rad):
 cu=bpy.data.curves.new('1002 '+name,'CURVE');cu.dimensions='3D';cu.bevel_depth=rad;cu.bevel_resolution=1;sp=cu.splines.new('POLY');sp.points.add(len(pts)-1)
 for p0,x in zip(sp.points,pts):p0.co=(*x,1)
 cu.materials.append(material);o=bpy.data.objects.new('1002 '+name,cu);bpy.context.collection.objects.link(o);o['985 candidate']=True;new.append(o.name)
tiers=[(115.5,122.8),(122.8,129.8),(129.8,136.3),(136.3,141.6),(141.6,145.2)]
for j,(lo,hi) in enumerate(tiers):
 N=4 if j<2 else 3 if j<4 else 2
 for side in range(4):
  theta=side*np.pi/2
  for k in range(N):
   phi=theta+((k+.5)/N-.5)*np.pi/2
   # Thin vertical intermediate mullions inside the curved glass panel.
   pts=[xyz(y,phi,.18) for y in np.linspace(lo+.25,lo+(hi-lo)*.7,7)]
   curve(f'glass upright {j}-{side}-{k}',pts,dark,.115)
   # Short side ribs separate actual stepped crown bays.
   phi=theta+(k/N-.5)*np.pi/2
   pts=[xyz(y,phi,.16) for y in np.linspace(lo+.1,lo+(hi-lo)*.58,7)]
   curve(f'pane edge {j}-{side}-{k}',pts,dark,.19)
 # Main horizontal collar at base of each row, source has a gray masonry belt.
 pts=[xyz(lo+.20,phi,.22) for phi in np.linspace(0,2*np.pi,97)]
 curve(f'collar {j}',pts,trim,.17)
rep={'existingArchCurvesThickened':len(arcs),'newPhysicalTrimCurves':len(new),'profileShared':True,'limits':'Inferred physical glass panel ribs guided by close actual licensed 2013 photo and 2026 source. Not exact measured individual ribs. 1001 projected atlas rejected due sky leaks, no distorted source texture attached.'};(p/'crown-detail-1002-public.json').write_text(json.dumps(rep,indent=2));print('1002',rep,flush=True)
