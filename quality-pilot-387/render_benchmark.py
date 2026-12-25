"""Native-size actual render suite. Fixed calibrated heldout camera at four headings,
translated eye-height scene, day/night material changes on one scene geometry.
All masks/texture sources independent of the withheld camera."""
import bpy,json,sys,math,os,time
from pathlib import Path
from mathutils import Vector,Matrix,Quaternion
root=Path.cwd();out=root/'quality-pilot-387';scene=bpy.context.scene;cam=scene.camera;assets=root/'release382/Full-scene';m=json.load(open(assets/'scene-manifest.json'));cases={q['heading']:q for q in json.load(open(out/'reference-cases.json'))}
C=Matrix(((1,0,0),(0,0,-1),(0,1,0)));env=next(x for x in scene.world.node_tree.nodes if x.type=='TEX_ENVIRONMENT');nodes=scene.world.node_tree.nodes;illum=nodes['World illumination'];cameraSky=nodes['Camera sky radiance'];gloss=nodes['Glossy physical sky'];skyobj=bpy.data.objects['fixed source-material far skyline depth mesh'];skyMat=skyobj.data.materials[0];skyImage=next(x for x in skyMat.node_tree.nodes if x.type=='TEX_IMAGE')
baseSky=env.image;baseCity=skyImage.image
# Keep material/visibility mode changes reversible in a single experience.
baseSkyHidden=skyobj.hide_render;baseDuskVisibility={o.name:o.hide_render for o in bpy.data.objects if o.get('dusk_photosurface_replace')};_nightMaterialCache={}
def position(heading,lateral=False):
 q=cases[heading];P=Vector(q['cameraWorldM'])
 if lateral:
  P.x-=2.2;P.z+=4.2
  a,b,c=m['pavement']['planeYXZ'];y=a*P.x+b*P.z+c
  for q0 in m['pavement']['planeBands']:
   a,b,c=q0['planeYXZ'];lo,hi=q0['blendZ'];t=max(0,min(1,(P.z-lo)/(hi-lo)));t=t*t*(3-2*t);y=y*(1-t)+(a*P.x+b*P.z+c)*t
  P.y=y+1.65
 R=Quaternion(q['quatWXYZ']).to_matrix();cam.location=C@P;cam.rotation_euler=(C@R.transposed()@Matrix(((1,0,0),(0,-1,0),(0,0,-1)))).to_euler()
 cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=36/(2*math.tan(math.radians(q['fov'])/2));cam.data.clip_end=5000
 return list(P)
def lighting(mode):
 # Restore the actual pre-night material image and exact emission links/values
 # before any day/dusk render. Never treat a prior night texture as albedo.
 if mode!='night' and _nightMaterialCache:
  for mat,tex,oldImage,bs,oldColor,oldStrength,oldLinks in _nightMaterialCache.values():
   if tex is not None:tex.image=oldImage
   for link in list(bs.inputs['Emission Color'].links):mat.node_tree.links.remove(link)
   bs.inputs['Emission Color'].default_value=oldColor;bs.inputs['Emission Strength'].default_value=oldStrength
   for source in oldLinks:mat.node_tree.links.new(source,bs.inputs['Emission Color'])
  _nightMaterialCache.clear()
 if mode=='dusk':
  skyobj.hide_render=baseSkyHidden
  for name,hidden in baseDuskVisibility.items():
   obj=bpy.data.objects.get(name)
   if obj is not None:obj.hide_render=hidden
  env.image=baseSky;skyImage.image=baseCity;illum.inputs['Strength'].default_value=1.65;cameraSky.inputs['Strength'].default_value=1.;gloss.inputs['Strength'].default_value=1.05;scene.view_settings.exposure=0
 else:
  fn=out/'skyline-anchor'/f'skyline-{mode}-private.png'
  env.image=bpy.data.images.load(str(assets/(m['environment']['overcastDaySky']['file'] if mode=='day' else m['lightingVariants']['night']['skyFile'])),check_existing=True)
  # When private transfer is ready, keep identical far geometry. Otherwise show
  # physical geometry as fallback, not a false day/night texture claim.
  if fn.exists():skyImage.image=bpy.data.images.load(str(fn),check_existing=True);skyobj.hide_render=False
  else:skyobj.hide_render=True
  illum.inputs['Strength'].default_value=1.5 if mode=='day' else .85;cameraSky.inputs['Strength'].default_value=1.;gloss.inputs['Strength'].default_value=1.1 if mode=='day' else .82
  for obj in bpy.data.objects:
   if obj.get('dusk_photosurface_replace'):obj.hide_render=not skyobj.hide_render
 for o in bpy.data.objects:
  if o.type=='LIGHT':
   if o.data.type=='SUN':o.data.energy=.25 if mode=='day' else 0. if mode=='night' else .08
   elif o.name.startswith('lamp light'):o.data.energy=0 if mode=='day' else 160 if mode=='night' else 65
   elif o.name.startswith('installation light'):o.data.energy=0 if mode=='day' else 150 if mode=='night' else 100
  if o.type=='MESH' and o.name.startswith('luminous lamp shade'):
   p=o.data.materials[0].node_tree.nodes.get('Principled BSDF');p.inputs['Emission Strength'].default_value=0 if mode=='day' else 5 if mode=='night' else 3
 if mode=='night':
  # Existing separately licensed night front assets correspond to the prior
  # physical meshes. Real night maps glow, no guessed neon for unobserved surfaces.
  nameMap={'hsbc-facade.webp':'hsbc-night-body.webp','customs-facade.webp':'customs-night-body.webp','hsbc-crown.webp':'hsbc-night-crown.webp','merchants-facade.webp':None,'telegraph-facade.webp':'telegraph-night.webp','yokohama-facade.webp':'yokohama-night.webp','daily-news-facade.webp':'daily-news-night.webp','chartered-facade.webp':'chartered-night.webp','bank-of-china-facade.webp':'bank-of-china-night.webp','peace-facade.webp':'peace-night-body.webp'}
  for mat in bpy.data.materials:
   if not mat.name.startswith('landmark ') or not mat.use_nodes:continue
   p=mat.node_tree.nodes.get('Principled BSDF');ni=next((n for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image),None)
   if p is None:continue
   if mat.name not in _nightMaterialCache:
    _nightMaterialCache[mat.name]=(mat,ni,ni.image if ni else None,p,tuple(p.inputs['Emission Color'].default_value),float(p.inputs['Emission Strength'].default_value),[link.from_socket for link in p.inputs['Emission Color'].links])
   if ni:
    target=nameMap.get(Path(bpy.path.abspath(ni.image.filepath)).name)
    if target:
     ni.image=bpy.data.images.load(str(root/'bund-progress/public/facades'/target),check_existing=True);mat.node_tree.links.new(ni.outputs['Color'],p.inputs['Emission Color']);p.inputs['Emission Strength'].default_value=.58
   else:p.inputs['Emission Color'].default_value=(.24,.12,.044,1);p.inputs['Emission Strength'].default_value=.16
 return not skyobj.hide_render
scene.render.use_persistent_data=True;scene.cycles.use_adaptive_sampling=True;scene.cycles.adaptive_threshold=.018;scene.cycles.use_denoising=False
Q=[('west','dusk',768,64,False,False),('east','dusk',768,64,False,False),('north','dusk',768,32,False,False),('south','dusk',768,32,False,False),('west','dusk',768,48,True,True),('east','dusk',768,48,True,True),('east','day',768,40,True,True),('east','night',768,48,True,True),('west','night',768,48,True,True)]
args=sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []
if args:Q=[Q[int(i)] for i in args]
report=[]
for head,mode,size,samples,lateral,crowd in Q:
 name=f'final-{head}-{mode}'+('-walking' if lateral else '')+f'-{size}.png'
 if (out/name).exists():continue
 pos=position(head,lateral);active=lighting(mode)
 for o in bpy.data.objects:
  if o.name.startswith('synthetic visitor'):o.hide_render=not crowd
 scene.render.resolution_x=scene.render.resolution_y=size;scene.render.resolution_percentage=100;scene.cycles.samples=samples;scene.render.filepath=str(out/name)
 start=time.time();bpy.ops.render.render(write_still=True);assert (out/name).stat().st_size>10000
 report.append({'name':name,'heading':head,'mode':mode,'walkingPosition':lateral,'crowd':crowd,'size':size,'samples':samples,'fixedDepthSkyline':active,'position':pos,'seconds':time.time()-start})
 (out/'benchmark-render-report.json').write_text(json.dumps(report,indent=2));print('DONE',name,report[-1]['seconds'],flush=True)
