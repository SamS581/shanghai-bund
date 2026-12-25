"""Add a coherent simulated central street on the existing mapped road,
without inventing a road-grade correction. Historic municipal 4 through
lanes + 2 curb stopping bands inform the cross-section. Source photos show
the crossing near measured pedestrian-signal z67, but exact stripe width
and traffic timing are inferred. New licensed 3D vehicles are anonymous,
not exact dynamic reconstruction. Separate mode-driven lighting.
"""
import bpy,numpy as np,json,math,random
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'central-road-728';L=np.array(json.load(open(d/'mapped-cross-sections-728-private.json')))
zmin=-39.;zmax=100.;cross=67.15;crossHalf=2.55
# L = z, far x, near x, existing mapped road y. No prior ground height changes.
def interp(z,f):
 x0=np.interp(z,L[:,0],L[:,1]);x1=np.interp(z,L[:,0],L[:,2]);return float(x0+(x1-x0)*f),float(np.interp(z,L[:,0],L[:,3]))
def roadpos(z,f,lift=.025):
 x,y=interp(z,f);return (x,-z,y+lift)
def mat(name,col,rough=.75,metal=0.):
 m=bpy.data.materials.get(name) or bpy.data.materials.new(name);m.use_nodes=True;b=m.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*col,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return m
# Road texture independent of source appearance: fine physical asphalt
# aggregate, subtle broad patching. Retain underlying mapped road grade.
road=bpy.data.objects['mapped road west/east carriageways'];oldmat=next((m for m in road.data.materials if m and 'asphalt' in m.name.lower()),None)
assert oldmat
asphalt=mat('733 physical asphalt aggregate',(.066,.065,.059),.83)
n=asphalt.node_tree.nodes;l=asphalt.node_tree.links;bs=n.get('Principled BSDF');geo=n.new('ShaderNodeTexCoord')
noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=66.;noise.inputs['Detail'].default_value=2.;noise.inputs['Roughness'].default_value=.63;l.new(geo.outputs['Object'],noise.inputs['Vector'])
ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.elements[0].position=.14;ramp.color_ramp.elements[0].color=(.035,.037,.036,1);ramp.color_ramp.elements[1].position=.84;ramp.color_ramp.elements[1].color=(.092,.095,.088,1);l.new(noise.outputs['Fac'],ramp.inputs[0]);l.new(ramp.outputs['Color'],bs.inputs['Base Color'])
large=n.new('ShaderNodeTexNoise');large.inputs['Scale'].default_value=1.7;large.inputs['Detail'].default_value=2.;l.new(geo.outputs['Object'],large.inputs['Vector']);rough=n.new('ShaderNodeMapRange');rough.inputs['To Min'].default_value=.68;rough.inputs['To Max'].default_value=.93;l.new(large.outputs['Fac'],rough.inputs['Value']);l.new(rough.outputs['Result'],bs.inputs['Roughness'])
bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.28;bump.inputs['Distance'].default_value=.011;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
# Assign only central mapped road faces; neighboring road material intact.
road.data.materials.append(asphalt);mi=len(road.data.materials)-1;surfaceFaces=0
for poly in road.data.polygons:
 z=-float((road.matrix_world@poly.center).y)
 if zmin<=z<=132.:poly.material_index=mi;surfaceFaces+=1
def marking(name,col):
 m=mat(name,col,.83);n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');tc=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=48.;noise.inputs['Detail'].default_value=2.;l.new(tc.outputs['Object'],noise.inputs[0]);mix=n.new('ShaderNodeMixRGB');mix.blend_type='MULTIPLY';mix.inputs[0].default_value=.68;mix.inputs[1].default_value=(*col,1);l.new(noise.outputs['Fac'],mix.inputs[2]);l.new(mix.outputs[0],b.inputs['Base Color']);return m
white=marking('733 worn white lane paint',(.70,.71,.66));yellow=marking('733 worn yellow center paint',(.72,.49,.055))
# Thin tessellated painted strips on exact mapped grade (fraction of road
# cross section); no extra terrain/false dense depth. Batch by material.
V={};F={}
def strip(f0,f1,a,b,ma):
 if b<=a:return
 key=ma.name;v=V.setdefault(key,[]);fs=F.setdefault(key,[])
 zz=np.linspace(a,b,max(2,int(math.ceil((b-a)/.8))+1))
 for z0,z1 in zip(zz[:-1],zz[1:]):
  i=len(v);v.extend([roadpos(z0,f0),roadpos(z0,f1),roadpos(z1,f1),roadpos(z1,f0)]);fs.append((i,i+3,i+2,i+1))
def metr(f,width,a,b,ma):
 # local road width nearly constant ~18.6 m. Approx physical paint width.
 z=(a+b)/2;w=interp(z,1)[0]-interp(z,0)[0];r=width/max(w,1)/2;strip(f-r,f+r,a,b,ma)
segments=[(zmin,cross-crossHalf-1.2),(cross+crossHalf+1.2,zmax)]
# Outer stopping bands at 1/6 and 5/6; four through lanes.
for a,b in segments:
 for f in [1/6,2/6,4/6,5/6]:
  for z in np.arange(a,b,8.0):metr(f,.135,float(z),min(b,float(z+3.3)),white)
 for f in [.5-.007,.5+.007]:metr(f,.115,a,b,yellow)
 for f in [.022,.978]:metr(f,.115,a,b,white)
# One actual observed signal/crossing location, width/count inferred from
# photo cues. White zebra strips extend across the four travel lanes and
# both curb stopping bands; no crossing asserted beyond this source.
w=interp(cross,1)[0]-interp(cross,0)[0];stripeCount=0
for x in np.arange(.48,w-.48,.94):
 f=x/w;strip(f-.22/w,f+.22/w,cross-crossHalf,cross+crossHalf,white);stripeCount+=1
# Stop bars each direction before pedestrian crossing, across their two lanes.
strip(1/6,.5,cross-crossHalf-1.00,cross-crossHalf-.69,white);strip(.5,5/6,cross+crossHalf+.69,cross+crossHalf+1.0,white)
marks=0
for k,verts in V.items():
 me=bpy.data.meshes.new(k+' surface');me.from_pydata(verts,[],F[k]);me.update();o=bpy.data.objects.new(k+' central section',me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[k]);marks+=len(F[k])
# Reusable actual CC0 models. The source files were decoded into compatible
# GLB via lossless meshopt geometry and base-level KTX transcode. Instantiate
# asset collections only; no traffic drawn on any source image.
lib=p/'street-vehicles-726/vehicle-templates-730.blend';assert lib.exists()
with bpy.data.libraries.load(str(lib),link=False) as (avail,tgt):tgt.collections=[x for x in avail.collections if x.startswith('730 simulated ')]
col={x.name:x for x in tgt.collections if x}
assert len(col)==10,(len(col),list(col))
rng=np.random.default_rng(733);placements=[]
def spawn(kind,paint,z,f,direction,stopped=False):
 name=f'730 simulated {kind} {paint}';c=col[name];o=bpy.data.objects.new('733 anonymous traffic '+str(len(placements)),None);o.instance_type='COLLECTION';o.instance_collection=c;bpy.context.collection.objects.link(o)
 x,y=interp(z,f);x0,_=interp(z-.5,f);x1,_=interp(z+.5,f);theta=math.atan2(x1-x0,1);o.location=(x,-z,y+.012);o.rotation_euler[2]=theta+(0 if direction>0 else math.pi)
 length={'city-bus':12.4,'double-deck':12.4,'family-sedan':4.91,'suv':4.66}[kind];width={'city-bus':2.89,'double-deck':2.89,'family-sedan':2.10,'suv':2.14}[kind]
 placements.append({'kind':kind,'asset':name,'zM':float(z),'roadFraction':f,'direction':direction,'stopped':stopped,'centerWorldM':[x,y,z],'lengthM':length,'widthM':width,'rotationRad':float(o.rotation_euler[2])})
# Through cars placed with real dimensions and minimum longitudinal spacing
# by lane, no driving across a crosswalk in the still frame. Right-side
# traffic: west half for increasing z, east half for decreasing z.
for lane,f in enumerate([.25,5/12,7/12,.75]):
 direction=1 if f<.5 else -1;z=-30.+float(rng.uniform(0,7))
 while z<127:
  kind='family-sedan' if rng.random()<.72 else 'suv';length=4.91 if kind=='family-sedan' else 4.66
  if not (abs(z-cross)<crossHalf+length/2+2.5):
   spawn(kind,int(rng.integers(0,4 if kind=='family-sedan' else 3)),z,f,direction)
  z+=float(rng.uniform(17,25))
# The observed street photos show tour coaches and buses stopped near the
# buildings. Generic vehicle positions are simulated solely from source
# density/street context; no actual identity or exact pose reconstructed.
for kind,paint,z,f,dir in [('double-deck',0,39,.915,-1),('city-bus',0,85,.915,-1),('double-deck',0,94,.085,1),('city-bus',1,15,.085,1),('family-sedan',0,111,.915,-1),('suv',2,-8,.085,1)]:
 spawn(kind,paint,z,f,dir,True)
# Assert overlap-free same-lane placement and crossing clearance.
for i,a in enumerate(placements):
 for b in placements[i+1:]:
  if abs(a['roadFraction']-b['roadFraction'])<.08:
   assert abs(a['zM']-b['zM'])>(a['lengthM']+b['lengthM'])/2+1.0,(a,b)
 assert abs(a['zM']-cross)>crossHalf+a['lengthM']/2+.7,a
 # fit actual mapped width at center
 x0,_=interp(a['zM'],0);x1,_=interp(a['zM'],1)
 x=a['centerWorldM'][0]
 assert min(x-x0,x1-x)>a['widthM']/2-.10,a
# One actual three-view pedestrian/traffic signal center; phase is a
# simulated frozen green (source images include red and green phases).
signal=(-44.9625,-2.2545,67.1449);pole=mat('733 traffic signal pole',(.08,.08,.075),.57,.15);case=mat('733 traffic signal case',(.025,.028,.021),.6)
green=mat('733 signal green lamp',(.012,.55,.10),.32)
n=green.node_tree.nodes;bs=n.get('Principled BSDF');em=n.new('ShaderNodeValue');em.name='733 traffic signal strength';em.outputs[0].default_value=2.0;bs.inputs['Emission Color'].default_value=(.015,.8,.1,1);green.node_tree.links.new(em.outputs[0],bs.inputs['Emission Strength'])
def cube(name,xyz,dims,ma,bevel=.0):
 bpy.ops.mesh.primitive_cube_add(size=1,location=(xyz[0],-xyz[2],xyz[1]));o=bpy.context.object;o.name=name;o.dimensions=dims;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
 if bevel:
  m=o.modifiers.new('rounded housing','BEVEL');m.width=bevel;m.segments=2
 o.data.materials.append(ma);return o
sx,sy,sz=signal;ground=interp(sz,0)[1]
bpy.ops.mesh.primitive_cylinder_add(vertices=12,radius=.055,depth=max(.2,sy-ground),location=(sx,-sz,(sy+ground)/2));o=bpy.context.object;o.name='733 photo-located signal inferred pole';o.data.materials.append(pole)
cube('733 signal dark housing',(sx,sy,sz),(.13,.22,.28),case,.025)
cube('733 visible green signal lens',(sx+.074,sy,sz),(.022,.15,.13),green,.02)
# Physical warm pools from approximate urban street-lamp placement, without
# pretending these are measured fixture positions. Source photographs
# indicate strong amber road lighting. Kept off by day; controlled separately.
for i,(z,f) in enumerate([(12,.08),(42,.93),(67,.08),(91,.93),(120,.08)]):
 x,y=interp(z,f);la=bpy.data.lights.new('733 inferred street pool '+str(i),'AREA');la.shape='DISK';la.size=3.8;la.color=(1.,.71,.40);la.energy=0.;la['dusk']=900.;la['night']=1450.;o=bpy.data.objects.new(la.name,la);o.location=(x,-z,y+7.2);o.rotation_euler=(0,0,0);bpy.context.collection.objects.link(o)
rep={'surfaceFaceCount':surfaceFaces,'newPaintQuads':marks,'zebraStripes':stripeCount,'roadStationRangeM':[zmin,zmax],'trafficVehicles':len(placements),'stoppedVehicles':sum(a['stopped'] for a in placements),'genericVehicleKinds':{k:sum(a['kind']==k for a in placements) for k in ['family-sedan','suv','city-bus','double-deck']},'modeControlledStreetPools':5,'sourcePlan':'https://www.shanghai.gov.cn/nw9822/20200906/0001-9822_397502.html','limitations':'Historic municipal plan 4 through lanes + 2 stopping bands, lane markings and individual traffic locations simulated. Observed actual signal center from 3 native training views; curb grade remains earlier mapped. No precise current lane survey or real traffic reconstruction.'}
(p/'central-road-728/street-733-report-public.json').write_text(json.dumps(rep,indent=2));(p/'central-road-728/street-733-placements-private.json').write_text(json.dumps(placements,indent=2));print('733',rep,flush=True)
