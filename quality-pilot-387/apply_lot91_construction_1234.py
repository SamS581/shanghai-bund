"""As-of-Nov-2026 North Bund Lot 91 construction candidate, not the
planned completed 480m design. Site-constrained source-fit core envelope,
source-supported static UV radiance, modeled floor/cage detail on unknown
surfaces, and no cranes or claims of exact unobserved construction."""
import bpy,json,os,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/lot91-1227';d=p/'atlas-1233';r=json.load(open(p/'profile-1231-public.json'));a=json.load(open(d/'atlas-1233-public.json'));assert r['siteContained'];cx,cz=r['centerXZ'];lev=np.asarray(a['profileY']);rad=np.asarray(a['profileRadii']);minY=float(lev[0]);top=float(lev[-1]);h0=r['wideBandBottomY'];h1=r['wideBandTopY'];h2=r['upperJacketY'];assert r['constructionSiteClearanceM']>=0
# Actual world-space center and profile. No invented completed crown.
objects=[];switches=[]
def pt(x,y,z):return [float(x),float(-z),float(y)]
def make_ma():
 ma=bpy.data.materials.new('1234 Lot91 construction observed upper surfaces');ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;n.clear();output=n.new('ShaderNodeOutputMaterial');bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Roughness'].default_value=.79;bs.inputs['Metallic'].default_value=.08
 uv=n.new('ShaderNodeTexCoord')
 def tex(mode):
  t=n.new('ShaderNodeTexImage');t.image=bpy.data.images.load(str(d/(mode+'-rgba.png')),check_existing=True);t.extension='REPEAT';l.new(uv.outputs['UV'],t.inputs['Vector']);return t
 day=tex('day');dusk=tex('dusk');sep=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],sep.inputs[0])
 ramp=n.new('ShaderNodeValToRGB');ramp.color_ramp.interpolation='CONSTANT';R=ramp.color_ramp
 # Fallback palette explicitly inferred from real construction-stage colors,
 # not native texture where unsupported. UV V is height normalized.
 colors=[(0,(.082,.112,.13,1)),((h0-minY)/(top-minY),(.52,.52,.51,1)),((h1-minY)/(top-minY),(.19,.135,.13,1)),((h2-minY)/(top-minY),(.28,.26,.24,1))]
 R.elements[0].position=colors[0][0];R.elements[0].color=colors[0][1];R.elements[1].position=colors[-1][0];R.elements[1].color=colors[-1][1]
 for k,c in colors[1:-1]:R.elements.new(k).color=c
 l.new(sep.outputs['Y'],ramp.inputs[0]);daymix=n.new('ShaderNodeMixRGB');l.new(day.outputs['Alpha'],daymix.inputs[0]);l.new(ramp.outputs[0],daymix.inputs[1]);l.new(day.outputs['Color'],daymix.inputs[2]);l.new(daymix.outputs[0],bs.inputs['Base Color'])
 # Dusk photographic appearance selected only where source support. Night
 # approximated by reduced dusk color, no observed exact night sky claim.
 em=n.new('ShaderNodeEmission');l.new(dusk.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=1.;weight=n.new('ShaderNodeMath');weight.operation='MULTIPLY';l.new(dusk.outputs['Alpha'],weight.inputs[0]);weight.inputs[1].default_value=0.;mix=n.new('ShaderNodeMixShader');l.new(weight.outputs[0],mix.inputs[0]);l.new(bs.outputs[0],mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],output.inputs['Surface'])
 switches.append((weight,em));return ma
atlas=make_ma()
def solid(name,c,rough=.8,metal=0):
 ma=bpy.data.materials.new('1234 '+name);ma.use_nodes=True;b=ma.node_tree.nodes.get('Principled BSDF');b.inputs['Base Color'].default_value=(*c,1);b.inputs['Roughness'].default_value=rough;b.inputs['Metallic'].default_value=metal;return ma
frame=solid('modeled exposed cage gray steel',(.24,.23,.21),.74,.13);slab=solid('modeled floor band concrete',(.17,.15,.14),.86);jacket=solid('modeled temporary protection panel',(.45,.46,.45),.8,.08);opaque=solid('modeled base construction glazing',(.07,.09,.11),.38,.10)
def ring_mesh(name,profile,material,segments=64,uvmap=True):
 V=[];F=[];U=[]
 for y,rr in profile:
  for j in range(segments):
   t=2*math.pi*j/segments;V.append(pt(cx+rr*math.cos(t),y,cz+rr*math.sin(t)))
 for i in range(len(profile)-1):
  for j in range(segments):
   k=(j+1)%segments;F.append([i*segments+j,(i+1)*segments+j,(i+1)*segments+k,i*segments+k]);u0=j/segments;u1=(j+1)/segments;v0=(profile[i][0]-minY)/(top-minY);v1=(profile[i+1][0]-minY)/(top-minY);U.append([(u0,v0),(u0,v1),(u1,v1),(u1,v0)])
 me=bpy.data.meshes.new('1234 '+name);me.from_pydata(V,[],F);me.update();obj=bpy.data.objects.new('1234 Lot91 '+name,me);bpy.context.collection.objects.link(obj);me.materials.append(material);objects.append(obj)
 if uvmap:
  layer=me.uv_layers.new(name='fixed Lot91 surface UV')
  for face,coords in zip(me.polygons,U):
   face.use_smooth=True
   for i,c in zip(face.loop_indices,coords):layer.data[i].uv=c
 return obj
profile=list(zip(lev.tolist(),rad.tolist()));ring_mesh('measured source envelope',profile,atlas)
# Thin bounded physical edges add construction-depth, not flat pseudo texture.
for y in [h0,h0+1.5,h1-1.2,h1,h2,h2+.6]:
 rr=float(np.interp(y,lev,rad));ring_mesh('protective band lip %.1f'%y,[(y-.16,rr),(y,rr+.42),(y+.20,rr+.42),(y+.35,rr)],jacket,64)
# Infer regular floor joints only in exposed unfinished section. Source
# photos show repeated frame levels but exact spacing not independently measured.
for y in np.arange(h1+7,h2-2,5.2):
 rr=float(np.interp(y,lev,rad));ring_mesh('upper unfinished floor edge %.1f'%y,[(y-.08,rr),(y+.08,rr+.13),(y+.16,rr)],slab,48)
# Model a restrained upper cage frame with visible open bays; no crane or
# imagined future tower crown. Radius remains inside observed envelope.
V=[];F=[]
for i in range(24):
 t=2*math.pi*i/24;r0=float(np.interp(h2+1,lev,rad))-.55;r1=float(rad[-1])-.45;side=np.array([-math.sin(t),math.cos(t)])
 for y,rr in [(h2+1,r0),(top-.4,r1)]:
  xy=np.array([cx,cz])+rr*np.array([math.cos(t),math.sin(t)])
  for sign in [-1,1]:
   for off in [-.20,.20]:
    pos=xy+side*sign*.28+np.array([math.cos(t),math.sin(t)])*off;V.append(pt(pos[0],y,pos[1]))
 j=8*i;F.extend([[j,j+1,j+5,j+4],[j+1,j+3,j+7,j+5],[j+3,j+2,j+6,j+7],[j+2,j,j+4,j+6]])
me=bpy.data.meshes.new('1234 upper cage posts');me.from_pydata(V,[],F);me.update();o=bpy.data.objects.new('1234 Lot91 modeled temporary core frame',me);bpy.context.collection.objects.link(o);me.materials.append(frame);objects.append(o)
for y in [h2+3,(h2+top)/2,top-.4]:
 rr=float(np.interp(y,lev,rad));ring_mesh('upper core horizontal frame %.1f'%y,[(y-.3,rr),(y+.2,rr)],frame,48)
# Candidate may be toggled without changing any prior scene object.
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);show=os.getenv('BUND_LOT91_VISIBLE','1')=='1'
 for obj in objects:obj.hide_render=not show
 for weight,em in switches:
  weight.inputs[1].default_value={'day':0.,'dusk':.88,'night':.63}.get(m,0.);em.inputs[1].default_value=.66 if m=='night' else 1.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-lot91-1234-public.json').write_text(json.dumps({'objectCount':len(objects),'meshTriangles':sum(sum(max(0,len(poly.vertices)-2) for poly in o.data.polygons) for o in objects),'centerXZ':r['centerXZ'],'topY':top,'siteClearanceM':r['constructionSiteClearanceM'],'selected':False,'limits':'As-built approximate construction-stage shape, observed UV support incomplete. Thin floor/cage details explicitly modeled, no future completed tower or crane geometry; night color inferred from dusk. Actual whole-photo and translated render checks required.'},indent=2));print('1234 Lot91 objects',len(objects),'core top',top,flush=True)
