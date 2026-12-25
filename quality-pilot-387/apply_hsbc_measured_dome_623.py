"""Replace only the inaccurate HSBC roof/lantern with fitted 3D curved cap
and projecting ring. Preserve actual historic drum and lower architecture;
source-covered areas use native photo colors, backside physical fallback.
Ring profile and columns modeled from source evidence, no dense-scan claim."""
import bpy,numpy as np,math,bmesh,json
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-dome-native-622';f=json.load(open(p/'hsbc-dome-619/dome-fit-620-private.json'));ring=json.load(open(p/'hsbc-dome-619/lantern-ring-fit-621-private.json'));bake=json.load(open(d/'bake-report-private.json'))
cx,cz=f['centerXZ'];trim=bake['geometry']['trimBaseY'];top=f['topY'];r0=f['radiusM'];rt=f['topRadiusM'];base=f['baseY'];rx,rz=ring['centerXZ'];ry=ring['ringHeightM'];RR=ring['ringRadiusM']
def B(v):return (float(v[0]),float(-v[2]),float(v[1]))
def image(n,path):
 q=n.new('ShaderNodeTexImage');q.image=bpy.data.images.load(str(path),check_existing=True);q.image.pack();q.extension='REPEAT';return q
def mat(name,col,roof=False,dark=False):
 ma=bpy.data.materials.new(name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=.65 if roof else .77;bs.inputs['Specular IOR Level'].default_value=.19
 tex=n.new('ShaderNodeTexCoord');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=60.;noise.inputs['Detail'].default_value=2.5;l.new(tex.outputs['Object'],noise.inputs['Vector']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.10;bump.inputs['Distance'].default_value=.013;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs['Normal'],bs.inputs['Normal'])
 night=n.new('ShaderNodeValue');night.name='623 night architectural glow';night.outputs[0].default_value=0.;l.new(night.outputs[0],bs.inputs['Emission Strength']);bs.inputs['Emission Color'].default_value=(.23,.14,.055,1) if not dark else (.03,.025,.02,1)
 if roof:
  day=image(n,d/'dome-day-rgba.png');dusk=image(n,d/'dome-dusk-rgba.png');mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(*col,1);l.new(day.outputs['Color'],mix.inputs[2]);l.new(day.outputs['Alpha'],mix.inputs[0]);l.new(mix.outputs[0],bs.inputs['Base Color'])
  # Partial dusk observed color, physically shaded fallback elsewhere.
  mode=n.new('ShaderNodeValue');mode.name='623 actual dusk roof radiance';mode.outputs[0].default_value=0.;w=n.new('ShaderNodeMath');w.operation='MULTIPLY';l.new(dusk.outputs['Alpha'],w.inputs[0]);l.new(mode.outputs[0],w.inputs[1]);g=n.new('ShaderNodeMath');g.operation='MULTIPLY';l.new(w.outputs[0],g.inputs[0]);g.inputs[1].default_value=.42;em=n.new('ShaderNodeEmission');l.new(dusk.outputs['Color'],em.inputs[0]);m=n.new('ShaderNodeMixShader');l.new(g.outputs[0],m.inputs[0]);l.new(bs.outputs[0],m.inputs[1]);l.new(em.outputs[0],m.inputs[2]);l.new(m.outputs[0],out.inputs['Surface'])
 return ma
roofmat=mat('623 measured HSBC dome roof',(.185,.178,.159),roof=True);stone=mat('623 lantern limestone',(.225,.205,.173));dark=mat('623 lantern dark interior',(.043,.041,.037),dark=True)
def mesh(name,V,F,U,material):
 me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in V],[],F);me.update();o=bpy.data.objects.new('landmark 178407325 part 623 '+name,me);bpy.context.collection.objects.link(o);me.materials.append(material);uv=me.uv_layers.new(name='Fixed dome photo UV')
 for poly,coords in zip(me.polygons,U):
  poly.use_smooth=True
  for k,xy in zip(poly.loop_indices,coords):uv.data[k].uv=xy
 o.pass_index=6002;return o
def lathe(name,center,profile,material,segments=96):
 X,Z=center;V=[];F=[];UV=[];N=len(profile)
 for j,(y,r) in enumerate(profile):
  for i in range(segments):
   th=2*math.pi*i/segments;V.append((X+r*math.cos(th),y,Z+r*math.sin(th)))
 for j in range(N-1):
  for i in range(segments):
   k=(i+1)%segments;F.append((j*segments+i,(j+1)*segments+i,(j+1)*segments+k,j*segments+k));u0=i/segments;u1=(i+1)/segments;v0=j/(N-1);v1=(j+1)/(N-1);UV.append([(u0,v0),(u0,v1),(u1,v1),(u1,v0)])
 return mesh(name,V,F,UV,material)
def cylinder(name,x,z,lo,hi,rad,ma,segments=20):
 return lathe(name,(x,z),[(lo,0.001),(lo,rad),(hi,rad),(hi,.001)],ma,segments)
# Original dome and lantern from part7 replaced; retain actual dome drum.
o=bpy.data.objects['landmark 178407325 part 7'];o.hide_render=True;o.hide_viewport=True
# Remove existing duplicate high roof/lantern faces inside dome footprint,
# but retain decorative drum stone around the outside of the curved cap.
removed=[]
for part in [3,6]:
 o=bpy.data.objects[f'landmark 178407325 part {part}'];M=o.matrix_world;bm=bmesh.new();bm.from_mesh(o.data);bad=[]
 for face in bm.faces:
  V=np.array([M@v.co for v in face.verts]);cc=V.mean(0);rad=np.linalg.norm(cc[:2]-np.array([cx,-cz]))
  if V[:,2].min()>trim-.1 and rad<7.8 and V[:,2].max()>trim+.5:bad.append(face)
 bmesh.ops.delete(bm,geom=bad,context='FACES');bm.to_mesh(o.data);bm.free();o.data.update();removed.append({'part':part,'removedFaces':len(bad)})
# Actual smooth cap trim behind ornate stone drum, no hemisphere pole
# stretching. UV V is linear in measured height, not angular radius.
prof=[]
for y in np.linspace(trim,top,72):
 t=(y-base)/(top-base);r=math.sqrt(rt*rt+(r0*r0-rt*rt)*(1-t*t));prof.append((float(y),r))
lathe('curved measured dome cap',(cx,cz),prof,roofmat,144)
lathe('lantern lower stone sill',(rx,rz),[(top-.07,rt+.15),(top+.08,rt+.15),(top+.18,rt-.09)],stone,96)
# Eight open bays with slim masonry columns and dark interior. The real
# ring measurement fixes central silhouette and physical height.
cylinder('lantern inner dark core',rx,rz,top+.12,ry-.10,1.12,dark,64)
for i in range(8):
 th=2*math.pi*i/8;cylinder(f'lantern column {i}',rx+2.10*math.cos(th),rz+2.10*math.sin(th),top+.14,ry-.17,.25,stone,16)
lathe('lantern projecting canopy',(rx,rz),[(ry-.20,2.20),(ry-.11,RR),(ry+.05,RR),(ry+.23,RR*.82),(ry+.39,1.05),(ry+.42,.01)],stone,144)
# Recenter extant finial and flagpole to observed canopy axis, do not alter
# visible original height or topology.
for part in [8,9]:
 o=bpy.data.objects.get(f'landmark 178407325 part {part}')
 if o:o.location.x+=rx+54.38955899912937;o.location.y-=rz-184.19030096573297
rep={'removedOldFaces':removed,'roofCenterXZ':f['centerXZ'],'trimBaseY':trim,'upperRoofY':top,'canopyRingHeightM':ry,'canopyRingRadiusM':RR,'measuredMedianEdgePx':f['medianEdgeErrorPx'],'ringMedianEdgePx':ring['medianErrorPx'],'newColumns':8,'limits':'Upper silhouette and canopy ring measured from actual training views. Lower cap trimmed behind existing ornamental drum, column size and profile modeled. Source texture support partial. Actual validation required.'};(d/'scene-report-623-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
bpy.ops.wm.save_as_mainfile(filepath=str(p/'quality-pilot-623-hsbc-measured-dome-candidate.blend'))
