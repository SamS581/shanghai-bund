"""Generic high-quality CC0 physical day sky and scanned asphalt/stone
materials on actual candidate upper path. Same geometry and cameras;
not the exact Shanghai sky capture or surveyed pavement material."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_fudu_named_low_landmarks_1625.py').read_text()
exec(compile(src.split('# same camera plus actual closer café')[0].replace('fudu-named-landmarks-1625','fudu-lighting-materials-1630'),'fudu_named_setup','exec'))
O=J/'fudu-lighting-materials-1630';O.mkdir(exist_ok=True);DA=J/'external-day-assets-1629';manifest=json.load(open(DA/'official-assets-public.json'));assets={(x['asset'],x['map']):x for x in manifest['assets']}
# Generic real overcast pure-sky illumination; scale to approximate
# median nearby source sky brightness (not calibrated weather).
sky=bpy.data.images.load(str(DA/assets['mud_road_puresky','hdri']['filename']));nx,ny=sky.size[:];flat=np.empty(nx*ny*4,dtype='f4');sky.pixels.foreach_get(flat);im=flat.reshape(ny,nx,4);Luma=im[...,0:3]@np.array([.2126,.7152,.0722]);sample=Luma[int(.58*ny):int(.78*ny),:];median=float(np.median(sample[np.isfinite(sample)]));target=json.load(open(DA/'nearby-source-sky-public.json'))['targetSkyLuminanceLinear'];strength=float(np.clip(target/max(median,1e-6),.005,25));del flat,im,Luma
w=bpy.data.worlds.new('1630 generic CC0 overcast pure sky');w.use_nodes=True;n=w.node_tree.nodes;l=w.node_tree.links;end=n.get('World Output');bg=n.get('Background');tex=n.new('ShaderNodeTexEnvironment');tex.image=sky;tex.interpolation='Linear';l.new(tex.outputs[0],bg.inputs[0]);bg.inputs[1].default_value=strength;s.world=w
s.view_settings.view_transform='Standard';s.view_settings.exposure=0.;s.view_settings.gamma=1.
# Explicit world-metre UVs on upward surface. Source scan real scale;
# use with current path axis, not double tiling geometry.
ob=bpy.data.objects.get('1620 rounded mapped upper public bypass candidate');assert ob
me=ob.data;UV=me.uv_layers.get('1630 world metres')or me.uv_layers.new(name='1630 world metres');coords=np.array([tuple(ob.matrix_world@v.co)for v in me.vertices],'f4');ids=np.array([k.vertex_index for k in me.loops]);UV.data.foreach_set('uv',coords[ids,:2].astype('f4').ravel());me.uv_layers.active=UV
def scanned(m,asset,scale):
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');texco=n.new('ShaderNodeTexCoord');mul=n.new('ShaderNodeVectorMath');mul.operation='SCALE';mul.inputs[3].default_value=1/scale;l.new(texco.outputs['UV'],mul.inputs[0]);textures={}
 for key,cs in [('Diffuse','sRGB'),('Rough','Non-Color'),('nor_gl','Non-Color')]:
  row=assets[asset,key];t=n.new('ShaderNodeTexImage');i=bpy.data.images.load(str(DA/row['filename']),check_existing=True);i.colorspace_settings.name=cs;t.image=i;t.extension='REPEAT';t.interpolation='Linear';l.new(mul.outputs['Vector'],t.inputs['Vector']);textures[key]=t
 l.new(textures['Diffuse'].outputs[0],b.inputs['Base Color']);l.new(textures['Rough'].outputs[0],b.inputs['Roughness']);nm=n.new('ShaderNodeNormalMap');nm.space='TANGENT';nm.uv_map=UV.name;nm.inputs['Strength'].default_value=.68;l.new(textures['nor_gl'].outputs[0],nm.inputs['Color']);l.new(nm.outputs['Normal'],b.inputs['Normal']);return {'material':m.name,'asset':asset,'repeatM':scale}
mods=[scanned(me.materials[0],'clean_asphalt',2.1),scanned(me.materials[1],'granite_tile_04',2.0)]
# Additional low-amplitude world-scale tonal variation only on the
# two source-supported vegetation cover materials, staying within
# existing cover mesh. No new tree positions or unknown landscaping.
grassmods=[]
for m in bpy.data.materials:
 if 'Sentinel-classified vegetation roof cover' not in m.name and 'grass park slope inferred' not in m.name:continue
 n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');geo=n.new('ShaderNodeNewGeometry');t1=n.new('ShaderNodeTexNoise');t1.inputs['Scale'].default_value=1.5;t1.inputs['Detail'].default_value=4.;l.new(geo.outputs['Position'],t1.inputs[0]);mx=n.new('ShaderNodeMixRGB');l.new(t1.outputs['Fac'],mx.inputs[0]);mx.inputs[1].default_value=(.075,.14,.036,1);mx.inputs[2].default_value=(.17,.26,.075,1);l.new(mx.outputs[0],b.inputs['Base Color']);t2=n.new('ShaderNodeTexNoise');t2.inputs['Scale'].default_value=190.;t2.inputs['Detail'].default_value=3.;l.new(geo.outputs['Position'],t2.inputs[0]);bb=n.new('ShaderNodeBump');bb.inputs['Strength'].default_value=.28;bb.inputs['Distance'].default_value=.018;l.new(t2.outputs['Fac'],bb.inputs['Height']);l.new(bb.outputs[0],b.inputs['Normal']);grassmods.append(m.name)
report={'skyAsset':'mud_road_puresky','skyHDRMedianLinear':median,'nearbyImageTargetSkyLinear':target,'skyIntensityScale':strength,'mappedPathScannedMaterials':mods,'sourceCoverGrassMaterials':grassmods,'boundedPreviewTextureLimit':1024,'limits':'Generic CC0 physical materials and pure sky from different location, approximate day brightness matched nearby historical source image, no measured Shanghai textures or exact current weather; no geometry alteration, route selection or realism claim.'}
(O/'lighting-materials-public.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
# Same camera pair as actual named landmark render.
C1=np.array([712.985858,.58,324.563540]);fw1=np.array([-.997822703,-.054917001,-.036523644]);cases={'upper-public-bypass-day':(C0,fw0),'cafe-close-day':(C1,fw1)};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases)
# Temporary union of expanded direct-view frusta to bound CPU memory.
# Retain all selected cameras' direct geometry; indirect lighting may differ.
exec(compile((p/'preview_prune_common_geometry_1641.py').read_text(),'preview_prune','exec'))
rows_cam=[]
for key in keys:
 c,fw=cases[key];rows_cam.append((world(c),world(fw).to_track_quat('-Z','Y'),math.atan(18./23.),math.atan((18.*s.render.resolution_y/s.render.resolution_x)/23.)))
prune=prune_for_camera_set(s,rows_cam,margin_deg=23.,near_keep_m=14.)
report['boundedPreviewPruning']={k:v for k,v in prune.items() if k not in ('hiddenNames','outsideAllNames')};(O/'frustum-prune-private.json').write_text(json.dumps(prune));(O/'lighting-materials-public.json').write_text(json.dumps(report,indent=2))
s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.samples=16;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075;rows=[]
for key in keys:
 c,fw=cases[key];cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':c.tolist(),'actualRender':True,'seconds':time.time()-t});report['renders']=rows;(O/'lighting-materials-public.json').write_text(json.dumps(report,indent=2));print(rows[-1],flush=True)
