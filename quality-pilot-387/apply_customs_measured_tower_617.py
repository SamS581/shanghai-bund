"""Replace the visibly sloping authored Customs clock shaft with measured
upright structure. Real photographic wall appearances are fixed local UVs.
Mode-specific daylight/dusk textures, physical stone and narrow recessed
windows; reproduce actual approximate architectural cornices in solid 3D.
Keep main roof/lantern and flagpole. Only candidate until heldout renders."""
import bpy,bmesh,math,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'customs-tower-native-614';core=json.load(open(p/'customs-south-clock-592/tower-shell-fit-611-private.json'))['fit'];shaft=json.load(open(p/'customs-south-clock-592/lower-shaft-fit-612-private.json'))
def B(v): return (float(v[0]),float(-v[2]),float(v[1]))
def geom(f):
 a=math.radians(f['orientationEastDeg']);E=np.array([math.cos(a),0,math.sin(a)]);N=np.array([math.sin(a),0,-math.cos(a)]);C=np.array([f['centerXZ'][0],0,f['centerXZ'][1]]);he,hn=f['halfWidthsM'];return C,E,N,he,hn
def world(f,face,u,v,offset=0.):
 C,E,N,he,hn=geom(f);n,t,hw={'east':(E,-N,hn),'north':(N,E,he),'south':(-N,-E,he),'west':(-E,N,hn)}[face];depth=he if face in ('east','west') else hn
 return C+n*(depth+offset)+t*((u-.5)*2*hw)+np.array([0,f['bottomHeightM']+(f['topHeightM']-f['bottomHeightM'])*v,0])
def image_node(n,pth):
 x=n.new('ShaderNodeTexImage');x.image=bpy.data.images.load(str(pth),check_existing=True)
 if not x.image.packed_file:x.image.pack()
 x.extension='EXTEND';return x
def material(name,kind=None,face=None):
 ma=bpy.data.materials.new(name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Roughness'].default_value=.76;bs.inputs['Specular IOR Level'].default_value=.22;stone=(.223,.185,.146,1.)
 bs.inputs['Base Color'].default_value=stone
 noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=45;noise.inputs['Detail'].default_value=3.;tex=n.new('ShaderNodeTexCoord');l.new(tex.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12;bump.inputs['Distance'].default_value=.017;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 night=n.new('ShaderNodeValue');night.name='617 night masonry glow';night.outputs[0].default_value=0.;l.new(night.outputs[0],bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.24,.11,.035,1)
 if kind is None or face=='west':return ma
 al=image_node(n,d/f'{kind}-{face}-albedo.png');obs=image_node(n,d/f'{kind}-{face}-day-observed.png');du=image_node(n,d/f'{kind}-{face}.png')
 mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=stone;l.new(al.outputs['Alpha'],mix.inputs[0]);l.new(al.outputs['Color'],mix.inputs[2]);l.new(mix.outputs[0],bs.inputs['Base Color'])
 # Preserve real textures in physically shaded stone; partial observed
 # radiance enhances details but lets the scene light maintain coherence.
 warm=n.new('ShaderNodeMixRGB');warm.blend_type='MULTIPLY';warm.inputs[0].default_value=1.;warm.inputs[2].default_value=(1.,.62,.28,1);l.new(mix.outputs[0],warm.inputs[1]);l.new(warm.outputs[0],bs.inputs['Emission Color'])
 day=n.new('ShaderNodeValue');day.name='617 true day radiance';day.outputs[0].default_value=0.;dusk=n.new('ShaderNodeValue');dusk.name='617 true dusk radiance';dusk.outputs[0].default_value=0.
 def layer(base,s,fac,strength):
  w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(s.outputs['Alpha'],w.inputs[0]);l.new(fac.outputs[0],w.inputs[1]);g=n.new('ShaderNodeMath');g.operation='MULTIPLY';l.new(w.outputs[0],g.inputs[0]);g.inputs[1].default_value=strength
  em=n.new('ShaderNodeEmission');l.new(s.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(g.outputs[0],mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);return mix.outputs[0]
 a=layer(bs.outputs[0],obs,day,.52)
 # Dusk shaft's lower roof occlusions are deliberately not emitted; day
 # rectification carries the sharper physical detail for these surfaces.
 a=layer(a,du,dusk,.38 if kind=='clock' else .20);l.new(a,out.inputs['Surface']);return ma
base=material('617 solid tower cornice masonry');reveal=material('617 recessed stone reveals')
def mesh(name,V,F,uvs,matids,mats):
 me=bpy.data.meshes.new(name);me.from_pydata([B(x) for x in V],[],F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o)
 for ma in mats:me.materials.append(ma)
 uv=me.uv_layers.new(name='Metric source facade')
 for i,(poly,coords,mi) in enumerate(zip(me.polygons,uvs,matids)):
  poly.material_index=mi
  for idx,xy in zip(poly.loop_indices,coords):uv.data[idx].uv=xy
 o.pass_index=6001;return o
def face_mesh(f,kind,face):
 mat=material(f'617 {kind} {face} physical source',kind,face);V=[];F=[];uvs=[];ids=[]
 def quad(a,b,c,d,uv,mi=0):
  j=len(V);V.extend([a,b,c,d]);F.append((j,j+1,j+2,j+3));uvs.append(uv);ids.append(mi)
 def wall(u0,u1,v0,v1,off=0.,mi=0):
  coords=[(u0,v0),(u0,v1),(u1,v1),(u1,v0)];quad(*[world(f,face,u,v,off) for u,v in coords],coords,mi)
 if kind=='clock' or face=='west':wall(0,1,0,1)
 else:
  # Three narrow actual window bays; approximate reveal depth. The
  # photograph keeps authentic glazing/mullions. No duplicate black billboards.
  cuts=[(0.278,.389),(.486,.595),(.687,.799)];v0=.14;v1=.90;start=0.
  for a,b in cuts:
   wall(start,a,0,1);wall(a,b,0,v0);wall(a,b,v1,1);dep=-.14;wall(a,b,v0,v1,dep)
   corners=[(a,v0),(a,v1),(b,v1),(b,v0)]
   for i in range(4):
    u,v=corners[i];j=(i+1)%4;u2,v2=corners[j];quad(world(f,face,u,v,0),world(f,face,u2,v2,0),world(f,face,u2,v2,dep),world(f,face,u,v,dep),[(0,0),(1,0),(1,1),(0,1)],1)
   start=b
  wall(start,1,0,1)
 return mesh('landmark 178407318 part 617 '+kind+' '+face,V,F,uvs,ids,[mat,reveal])
def ringbox(name,centerxz,orient,a,b,y0,y1):
 f={'centerXZ':centerxz,'orientationEastDeg':orient,'halfWidthsM':[a,b],'bottomHeightM':y0,'topHeightM':y1};V=[];F=[];uv=[];ids=[]
 for face in ['east','north','west','south']:
  coords=[(0,0),(0,1),(1,1),(1,0)];j=len(V);V.extend([world(f,face,u,v) for u,v in coords]);F.append((j,j+1,j+2,j+3));uv.append(coords);ids.append(0)
 # Closed horizontal ledges need caps, especially visible at elevated cameras.
 C,E,N,he,hn=geom(f)
 for y,rev in [(y1,False),(y0,True)]:
  j=len(V);a2=[C+E*he*e+N*hn*n+[0,y,0] for e,n in [(1,1),(1,-1),(-1,-1),(-1,1)]]
  V.extend(a2 if rev else a2[::-1]);F.append(tuple(range(j,j+4)));uv.append([(0,0),(1,0),(1,1),(0,1)]);ids.append(0)
 return mesh('landmark 178407318 part 617 '+name,V,F,uv,ids,[base])
# Keep lower roof and lantern/flagpole faces; explicitly remove existing
# sloped shaft, clock housing and former dials. No modification of body.
removed=[]
for part in [3,13,17]:
 o=bpy.data.objects[f'landmark 178407318 part {part}'];M=o.matrix_world;bm=bmesh.new();bm.from_mesh(o.data)
 bad=[]
 for f in bm.faces:
  P=np.array([M@v.co for v in f.verts]);r=np.linalg.norm(P[:,:2]-np.array([-59.08,-114.66]),axis=1)
  if P[:,2].max()>39.5 and P[:,2].min()<58.6 and r.min()<13.:bad.append(f)
 bmesh.ops.delete(bm,geom=bad,context='FACES');bm.to_mesh(o.data);bm.free();o.data.update();removed.append({'object':o.name,'facesRemoved':len(bad)})
for part in [14,15,16,18]:
 o=bpy.data.objects[f'landmark 178407318 part {part}'];o.hide_render=True;o.hide_viewport=True;removed.append({'object':o.name,'hidden':True})
oldmat=bpy.data.objects['corrected clock face 483 0'].data.materials[0]
for i in range(4):
 o=bpy.data.objects[f'corrected clock face 483 {i}'];o.hide_render=True;o.hide_viewport=True
# New broad pedestal runs from preserved parapet to measured shaft bottom.
cx=shaft['centerXZ'];a,b=shaft['halfWidthsM'];ori=shaft['orientationEastDeg'];bot=shaft['bottomHeightM'];top=shaft['topHeightM'];hx,hy=core['halfWidthsM'];ct=core['topHeightM'];cb=core['bottomHeightM']
ringbox('base pedestal',cx,ori,a+.90,b+.90,36.55,bot-.48)
ringbox('base moulded plinth',cx,ori,a+.38,b+.38,bot-.48,bot-.23)
ringbox('base narrow course',cx,ori,a+.18,b+.18,bot-.23,bot)
for face in ['east','north','south','west']:face_mesh(shaft,'shaft',face)
# Layered classical cornice; no interpolated sloped texture faces.
ringbox('shaft crown lower course',cx,ori,a+.13,b+.13,top,top+.24)
ringbox('shaft projecting cornice',cx,ori,a+.30,b+.30,top+.24,top+.56)
ringbox('shaft upper course',core['centerXZ'],ori,hx+.55,hy+.55,top+.56,cb-.32)
ringbox('clock sill',core['centerXZ'],ori,hx+.20,hy+.20,cb-.32,cb)
for face in ['east','north','south','west']:face_mesh(core,'clock',face)
ringbox('clock upper narrow cornice',core['centerXZ'],ori,hx+.16,hy+.16,ct,ct+.22)
ringbox('clock upper cap moulding',core['centerXZ'],ori,hx+.36,hy+.36,ct+.22,ct+.50)
# Accurate photo face disks in dusk/night only; actual daylight clock
# remains in full rectified image. No dark double clock layer.
for i,face in enumerate(['east','north','west','south']):
 f=core;C,E,N,he,hn=geom(f);n,t,hw={'east':(E,-N,hn),'north':(N,E,he),'south':(-N,-E,he),'west':(-E,N,hn)}[face]
 center=world(f,face,.5,.51,.07);radius=2.70;V=[center];uv=[(.5,.5)]
 for j in range(128):
  a=2*math.pi*j/128;V.append(center+radius*(math.cos(a)*t+math.sin(a)*np.array([0,1,0])));uv.append((.5+.5*math.cos(a),.5+.5*math.sin(a)))
 F=[(0,1+(j+1)%128,1+j) for j in range(128)];U=[[uv[k] for k in f0] for f0 in F]
 o=mesh('landmark 178407318 part 617 luminous dial '+face,V,F,U,[0]*len(F),[oldmat]);o.pass_index=6001
rep={'oldParts':removed,'clockHousingM':[2*hx,2*hy,ct-cb],'shaftM':[2*a if False else 2*shaft['halfWidthsM'][0],2*shaft['halfWidthsM'][1],top-bot],'bottomPedestalHeightM':[36.55,bot],'measuredFitPx':[core['medianReprojectionPx'],shaft['medianReprojectionPx']],'limits':'Measured upright rectilinear faces; modeled plinths, cornices and window reveals from actual source appearance. Preserve old lantern; unobserved west side generic stone. Real photo textures; selected only after actual heldout and translated rendering.'}
(d/'scene-report-617-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2));bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-617-customs-measured-tower-candidate.blend'))
