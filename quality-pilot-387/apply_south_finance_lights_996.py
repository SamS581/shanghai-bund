"""Conservative historical-source-inspired contemporary plausible illumination.
2018 licensed photo is not exact 2026 fixture state. Relative chromaticity
sampled from actual bright crown arches, bulb, lower façade. Physical
anchored arch accents and localized body uplights; no wrong-face projection.
All changes mode-gated to night and reversible."""
import bpy,json,math,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/south-finance-981';d=p/'commons-995';r=json.load(open(d/'lighting-995-public.json'))['observedBrightRegions'];prof=json.load(open(p/'crown-profile-983-public.json'))
assert bpy.data.objects.get('985 observed crown bulb')
def color(k,lo=.1):
 c=np.array(r[k]['linearRelativeColorRGB']);return tuple(np.maximum(c,lo))
white=color('whiteCrownArches');gold=color('goldCrownBulb');warm=color('warmLowerFacade',.06)
mat=bpy.data.materials.get('985 scalloped pale metal');assert mat
# Historic image shows partial crown illumination, not every horizontal belt.
# The accepted geometric ribs are copied only on selected arch curves, with
# a lower white accent on some tiers and a warmer bulb.
rows=[];values=[];lights=[]
def accent(ma,name,c,strength):
 m=ma.copy();m.name=name;n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');b.inputs['Emission Color'].default_value=(*c,1)
 t=n.new('ShaderNodeValue');t.name='996 night-only historical accent';t.outputs[0].default_value=0.;l.new(t.outputs[0],b.inputs['Emission Strength']);values.append((t,strength))
 return m
wm=accent(mat,'996 crown muted pale accent',white,.95);gm=accent(mat,'996 gold crown bulb',gold,1.4)
for o in bpy.data.objects:
 if not o.name.startswith('985 crown scallop ') or o.type!='CURVE':continue
 j,side,k=map(int,o.name.split()[-1].split('-'))
 # Four sides share the physical arch construction but only a subset
 # is illuminated; exact 2026 programming not known.
 if j>=3 or (j<=2 and (side+j+k*2)%4==0):
  o.data.materials[0]=wm;rows.append(o.name)
bulb=bpy.data.objects['985 observed crown bulb'];bulb.data.materials[0]=gm
front=prof['frontRightWorldM'];L=np.array(prof['frontLeftWorldM'])[[0,2]];R=np.array(front)[[0,2]];axis=np.array(prof['frontAxisXZ']);inward=np.array(prof['inwardAxisXZ']);depth=prof['inferredDepthM'];width=prof['frontWidthM']
P=[R,L,L+depth*inward,R+depth*inward];C=np.array(prof['crownCenterXZ'])
# Local facade washes along observed lower-body region; 2018 source shows
# the strongest warm light low on the body. Fixture wattage approximate;
# preserve original facade geometry and no global emissive override.
for i in [0,1,3]:
 a=P[i];b=P[(i+1)%4];edge=b-a;normal=np.array([edge[1],-edge[0]],float);normal/=np.linalg.norm(normal)
 if ((a+b)/2-C)@normal<0:normal=-normal
 for k,t in enumerate(np.linspace(.16,.84,4 if i==0 else 3)):
  x=a+edge*t;loc=x+normal*.9;pos=Vector((float(loc[0]),float(-loc[1]),.2));tar=Vector((float(x[0]),float(-x[1]),20.))
  ld=bpy.data.lights.new(f'996 inferred lower body wash {i}-{k}',type='SPOT');ld.color=warm;ld.energy=0.;ld.spot_size=math.radians(16);ld.spot_blend=.62;ld.shadow_soft_size=.22
  ob=bpy.data.objects.new(ld.name,ld);bpy.context.collection.objects.link(ob);ob.location=pos;ob.rotation_euler=(tar-pos).to_track_quat('-Z','Y').to_euler();lights.append((ld,800.))
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode)
 for n,energy in values:n.outputs[0].default_value=energy if mode=='night' else 0.
 for l,e in lights:l.energy=e if mode=='night' else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'selectedPhysicalArchCurves':len(rows),'lowerBodySpotlights':len(lights),'historicalSource':'Peter K Burian 2018 Wikimedia CC BY 4.0; relative light colors only','whiteRGB':white,'goldRGB':gold,'warmRGB':warm,'limits':'Approximate plausible nighttime architectural lighting referenced to historical actual photo and stated 2023 lighting update. Not measured contemporary photometry or exact LED programming. Requires actual rendered visual validation.'};(d/'scene-996-public.json').write_text(json.dumps(rep,indent=2));print('996',rep,flush=True)
