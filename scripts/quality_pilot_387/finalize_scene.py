"""Render-quality benchmark: calibrated stable pavement topology, 3D hedge, sky color,
and a single fixed native-photo far-depth surface for dusk. The far layer is optional
and only substitutes distant geometry within its geographic viewing wedge."""
import bpy,math,json,numpy as np,random
from pathlib import Path
from mathutils import Vector
ROOT=Path.cwd();REPO=ROOT/'bund-progress';AS=ROOT/'release382/Full-scene';OUT=ROOT/'quality-pilot-387';M=json.load(open(AS/'scene-manifest.json'));P=json.load(open(OUT/'paving-patterns.json'));rng=random.Random(3902)
def B(p):return (float(p[0]),float(-p[2]),float(p[1]))
def mat(name,color,rough=.65):
 m=bpy.data.materials.new(name);m.use_nodes=True;p=m.node_tree.nodes.get('Principled BSDF');p.inputs['Base Color'].default_value=(*color,1);p.inputs['Roughness'].default_value=rough;return m
def mesh(name,P,F,m,uv=None):
 a=bpy.data.meshes.new(name);a.from_pydata([B(x) for x in P],[],F);a.update();o=bpy.data.objects.new(name,a);bpy.context.collection.objects.link(o);a.materials.append(m)
 if uv is not None:
  l=a.uv_layers.new(name='UVMap')
  for i in a.loops:l.data[i.index].uv=uv[i.vertex_index]
 return o
def image(m,path,uv,nc=False):
 n=m.node_tree.nodes.new('ShaderNodeTexImage');n.image=bpy.data.images.load(str(path),check_existing=True);n.extension='REPEAT'
 if nc:n.image.colorspace_settings.name='Non-Color'
 m.node_tree.links.new(uv,n.inputs['Vector']);return n
def mathnode(m,operation,a,b=None):
 n=m.node_tree.nodes.new('ShaderNodeMath');n.operation=operation
 for j,v in enumerate((a,b)):
  if v is None:continue
  if isinstance(v,(int,float)):n.inputs[j].default_value=v
  else:m.node_tree.links.new(v,n.inputs[j])
 return n.outputs[0]
def texuv(m,name):
 n=m.node_tree.nodes.new('ShaderNodeUVMap');n.uv_map=name;return n.outputs[0]
def srgb_to_linear(v):return v/12.92 if v<.04045 else ((v+.055)/1.055)**2.4
# Exact stripe macro topology fit from training-only ortho maps. Fine material
# detail from original high-resolution CC0 granite scan, roughness/normal unchanged.
patterns={x['tile']:x for x in P['tiles']};materials=[]
for o in bpy.data.objects:
 if not o.name.startswith('photographic paving band '):continue
 tile=o.name.split()[-1];r=patterns.get(tile)
 if not r:continue
 m=mat('physically tiled paving '+tile,(.28,.28,.28),.72);n=m.node_tree.nodes;l=m.node_tree.links;bsdf=n.get('Principled BSDF')
 uv0=o.data.uv_layers.new(name='StripeUV');uv1=o.data.uv_layers.get('DetailUV');slope=r['slopeDzDx'];pitch=r['pitchM'];theta=math.atan(slope);c=math.cos(theta);si=math.sin(theta)
 for li in o.data.loops:
  x,y,z=o.data.vertices[li.vertex_index].co;X=x;Z=-y
  uv0.data[li.index].uv=((Z-slope*X)/pitch-r['phaseCenter']+.5,0)
  uv1.data[li.index].uv=((c*X+si*Z)/3.4,(-si*X+c*Z)/3.4)
 a=texuv(m,'StripeUV');sep=n.new('ShaderNodeSeparateXYZ');l.new(a,sep.inputs[0]);f=mathnode(m,'FRACT',sep.outputs[0]);d=mathnode(m,'ABSOLUTE',mathnode(m,'SUBTRACT',f,.5));band=mathnode(m,'LESS_THAN',d,r['bandWidthFraction']*.5)
 # Calibrated broad measured colour contrast. Grey material instead of baked people/shadows.
 light=srgb_to_linear(r['lightRGBGray'])*1.08;dark=srgb_to_linear(r['darkRGBGray'])*1.08
 mix=n.new('ShaderNodeMixRGB');mix.inputs[1].default_value=(light,light*.98,light*.95,1);mix.inputs[2].default_value=(dark,dark*.97,dark*.94,1);l.new(band,mix.inputs[0])
 det=texuv(m,'DetailUV');col=image(m,REPO/'public/materials/granite_tile_04_color.webp',det);gray=n.new('ShaderNodeRGBToBW');l.new(col.outputs[0],gray.inputs[0]);mr=n.new('ShaderNodeMapRange');mr.inputs['From Min'].default_value=.025;mr.inputs['From Max'].default_value=.24;mr.inputs['To Min'].default_value=.57;mr.inputs['To Max'].default_value=1.26;l.new(gray.outputs[0],mr.inputs[0]);mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;l.new(mix.outputs[0],mul.inputs[1]);l.new(mr.outputs[0],mul.inputs[2]);l.new(mul.outputs[0],bsdf.inputs['Base Color'])
 rough=image(m,REPO/'public/materials/granite_tile_04_roughness.webp',det,True);norm=image(m,REPO/'public/materials/granite_tile_04_normal.webp',det,True);l.new(rough.outputs[0],bsdf.inputs['Roughness']);nm=n.new('ShaderNodeNormalMap');nm.uv_map='DetailUV';nm.inputs['Strength'].default_value=.62;l.new(norm.outputs[0],nm.inputs['Color']);l.new(nm.outputs[0],bsdf.inputs['Normal'])
 o.data.materials.clear();o.data.materials.append(m);materials.append(tile)
# Rebuild one continuous hedge interior so its real leaf texture doesn't repeat
# as visible blocks. Real CC0 shrub instances remain as 3D surface detail.
for o in list(bpy.data.objects):
 if o.name.startswith('hedge interior core'):bpy.data.objects.remove(o,do_unlink=True)
path=sorted([(q[2],q[0]) for q in M['splat']['routePointsM']]);wn=sorted(M['westBorder']['nodes'],key=lambda q:q['zM'])
def interp(a,z):return float(np.interp(z,[q[0] for q in a],[q[1] for q in a]))
def wx(z):return interp(path,z)+interp([(q['zM'],q['smoothOffsetM']) for q in wn],z)
def gy(x,z):
 a,b,c=M['pavement']['planeYXZ'];y=a*x+b*z+c
 for q in M['pavement']['planeBands']:
  a,b,c=q['planeYXZ'];l,h=q['blendZ'];t=max(0,min(1,(z-l)/(h-l)));t=t*t*(3-2*t);y=y*(1-t)+(a*x+b*z+c)*t
 return y
hm=mat('continuous source-textured hedge leaf skin',(.05,.12,.025),.84);im=image(hm,AS/M['westBorder']['hedgeFaceFile'],texuv(hm,'UVMap'));hm.node_tree.links.new(im.outputs[0],hm.node_tree.nodes.get('Principled BSDF').inputs['Base Color'])
P0=[];F=[];UV=[]
for z in np.arange(80,294,.30):
 w=wx(z);y=gy(w,z);h=interp([(q['zM'],q['smoothTopHeightM']) for q in wn],z)
 points=[(w-.35,y+.23,z),(w-.32,y+h-.07,z),(w-1.55,y+h-.08,z),(w-1.60,y+.22,z)]
 P0.extend(points);UV.extend([(z/1.8,j/3.) for j in range(4)])
 if len(P0)>4:k=len(P0)-8;F.extend([(k+j,k+4+j,k+5+j,k+j+1) for j in range(3)])
mesh('continuous physical hedge',P0,F,hm,UV)
# Existing shrub instance meshes are actual 3D leaf clusters. Increase edge variation.
for o in list(bpy.data.objects):
 if o.name.startswith('hedge live leaves') and rng.random()<.85:
  o.location.x+=rng.uniform(-.12,.22);o.rotation_euler[2]+=rng.uniform(-.25,.25)
# Physically illuminated scene and sky: same LDR environment for camera and glossy
# reflection, neutral diffuse illumination avoids an artificially blue pavement.
s=bpy.context.scene;n=s.world.node_tree.nodes;l=s.world.node_tree.links;env=next(x for x in n if x.type=='TEX_ENVIRONMENT');env.image=bpy.data.images.load(str(OUT/'dusk-sky-consensus.png'),check_existing=True)
illum=n.get('World illumination');cam=n.get('Camera sky radiance');lp=next(x for x in n if x.type=='LIGHT_PATH');out=next(x for x in n if x.type=='OUTPUT_WORLD')
sat=n.new('ShaderNodeHueSaturation');sat.inputs['Saturation'].default_value=.28;l.new(env.outputs[0],sat.inputs['Color']);l.new(sat.outputs[0],illum.inputs['Color']);illum.inputs['Strength'].default_value=1.65
gloss=n.new('ShaderNodeBackground');gloss.name='Glossy physical sky';gloss.inputs['Strength'].default_value=1.05;l.new(env.outputs[0],gloss.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(lp.outputs['Is Glossy Ray'],mix.inputs[0]);l.new(illum.outputs[0],mix.inputs[1]);l.new(gloss.outputs[0],mix.inputs[2]);mix2=n.new('ShaderNodeMixShader');l.new(lp.outputs['Is Camera Ray'],mix2.inputs[0]);l.new(mix.outputs[0],mix2.inputs[1]);l.new(cam.outputs[0],mix2.inputs[2]);l.new(mix2.outputs[0],out.inputs[0])
# Water surface: gray-green river color, physically reflected skyline and small-scale anisotropic ripples.
water=bpy.data.materials['rough Huangpu water'];n=water.node_tree.nodes;l=water.node_tree.links;p=n.get('Principled BSDF');p.inputs['Base Color'].default_value=(.09,.095,.083,1);p.inputs['Metallic'].default_value=0;p.inputs['Roughness'].default_value=.23;p.inputs['IOR'].default_value=1.333
noise=next(q for q in n if q.type=='TEX_NOISE');coord=next(q for q in n if q.type=='TEX_COORD');mapping=n.new('ShaderNodeVectorMath');mapping.operation='MULTIPLY';mapping.inputs[1].default_value=(2.5,1.2,1);l.new(coord.outputs['Object'],mapping.inputs[0]);l.new(mapping.outputs[0],noise.inputs['Vector']);noise.inputs['Scale'].default_value=6.;noise.inputs['Detail'].default_value=5.
bump=next(q for q in n if q.type=='BUMP');bump.inputs['Strength'].default_value=.58;bump.inputs['Distance'].default_value=.034
# World-fixed, depth-varying skyline material; no per-view selection or blend.
q=np.load(OUT/'skyline-anchor/skyline-refined-mesh.npz');m=mat('fixed far city actual dusk radiance',(.0,.0,.0),.75);n=m.node_tree.nodes;l=m.node_tree.links;bsdf=n.get('Principled BSDF');tex=image(m,OUT/'skyline-anchor/skyline-refined-color.png',texuv(m,'UVMap'));tex.extension='CLIP';l.new(tex.outputs['Color'],bsdf.inputs['Emission Color']);bsdf.inputs['Emission Strength'].default_value=1.;l.new(tex.outputs['Alpha'],bsdf.inputs['Alpha']);o=mesh('fixed source-material far skyline depth mesh',q['positions'],q['triangles'],m,q['uv']);o['scope']='Dusk training photo with multi-view prior depths, not full 3D surveyed city. Physical close objects remain independent.'
# Keep measured 3D and OSM context available for other lighting conditions. Hide only
# objects which would overlap the far photographic depth wedge in dusk.
C=np.array(json.load(open(OUT/'skyline-anchor/report.json'))['sourceCameraWorldM']);hidden=[]
for obj in bpy.data.objects:
 if obj.name.startswith(('solid east context ','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support')):
  if obj.type!='MESH':continue
  c=obj.matrix_world@Vector(np.mean([list(v) for v in obj.bound_box],axis=0));w=np.array([c.x,c.z,-c.y]);v=w-C
  if v[0]>0 and abs(math.atan2(v[2],v[0]))<math.radians(43):
   obj['dusk_photosurface_replace']=True;obj.hide_render=True;hidden.append(obj.name)
s.cycles.samples=64;s.cycles.use_denoising=False;s.cycles.transparent_max_bounces=16
rep={'proceduralPatternTiles':len(materials),'sourceSky':'6 frozen training views, observed and smooth bounded lower sky extension','skyline':json.load(open(OUT/'skyline-anchor/refined-report.json')),'duskOnlyPhysicalObjectsTemporarilyHidden':len(hidden),'water':'Physically rendered reflection and anisotropic micro-ripples, approximate surface material. No static water photograph pasted over geometry.','limits':'Far city projected onto depth-varying fixed prior mesh, close surfaces independently physical. Compare all views; this is still a candidate.'}
(OUT/'quality-389-report.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True);bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'quality-pilot-finalized.blend'))
