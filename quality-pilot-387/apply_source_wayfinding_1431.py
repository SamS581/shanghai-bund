"""Optional solid physical wayfinding panels only after independent
native plane/texture checks and read-only actual scene duplicate audit.
Preserve measured front location, inferred 12cm cabinet depth and
matte/illuminated graphics. No generated lettering, no people baked.
Mode switch leaves original scene exact when disabled. Actual complete
appearance reserve and walking checks still required.
"""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/wayfinding-1425';s=p/'planes-1429';Q=json.load(open(s/'wayfinding-planes-1429-private.json'));audit=json.load(open(s/'active-wayfinding-1427-private.json'));a={q['candidateAxis']:q for q in audit};G=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement'];objects=[];mats=[];rows=[]
def gy(x,z):
 aa,b,c=G['planeYXZ'];y=aa*x+b*z+c
 for q in G['planeBands']:
  aa,b,c=q['planeYXZ'];lo,hi=q['blendZ'];t=np.clip((z-lo)/(hi-lo),0,1);t=t*t*(3-2*t);y=y*(1-t)+(aa*x+b*z+c)*t
 return y
def xyz(P):return (np.asarray(P)[:,[0,2,1]]*[1,-1,1]).tolist()
for q in Q:
 j=q['candidateAxis']
 if j not in (3,33) or not q['qualifiedTopPlane']:continue
 d=p/('texture-1430' if j==3 else 'texture-1428');report=json.load(open(d/('texture-1430-public.json' if j==3 else 'texture-1428-public.json')))
 if not report['qualifiedReserveTexture']:continue
 assert j in a,'must audit real active scene before addition'
 if a[j]['possibleDirectoryDuplicates']>0:print('1431 existing directory potential duplicate; not adding',j,flush=True);continue
 P=np.asarray(q['cornersWorldM']);N=np.asarray(q['normalWorld']);assert q['horizontalEnvelopeClearanceM']>1.;depth=.12;B=P-N*depth;faces=[(0,1,2,3),(7,6,5,4),(0,4,5,1),(3,2,6,7),(0,3,7,4),(1,5,6,2)]
 if np.dot(np.cross(P[1]-P[0],P[2]-P[0]),N)<0:faces=[tuple(reversed(i)) for i in faces]
 # Painted metal cabinet and physical front face. Source exposure is
 # not treated as absolute paint reflectance. Emission only actual gold.
 metal=bpy.data.materials.new(f'1431 directory {j} powder-coated dark gray');metal.use_nodes=True;bs=metal.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.033,.039,.036,1);bs.inputs['Roughness'].default_value=.48;bs.inputs['Metallic'].default_value=.24
 front=bpy.data.materials.new(f'1431 source directory {j} graphic physical');front.use_nodes=True;n=front.node_tree.nodes;l=front.node_tree.links;b=n.get('Principled BSDF');b.inputs['Roughness'].default_value=.40;b.inputs['Metallic'].default_value=.08
 tc=n.new('ShaderNodeUVMap');tc.uv_map='1431 front coordinates';im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/f'panel-{j:02d}-native-display-private.png'),check_existing=True);im.extension='CLIP';l.new(tc.outputs[0],im.inputs[0]);gm=n.new('ShaderNodeTexImage');gm.image=bpy.data.images.load(str(d/f'panel-{j:02d}-gold-emission-mask.png'),check_existing=True);gm.image.colorspace_settings.name='Non-Color';gm.extension='CLIP';l.new(tc.outputs[0],gm.inputs[0]);bw=n.new('ShaderNodeRGBToBW');l.new(gm.outputs['Color'],bw.inputs[0]);mix=n.new('ShaderNodeMixRGB');l.new(bw.outputs[0],mix.inputs[0]);mix.inputs[1].default_value=(.046,.055,.048,1);mix.inputs[2].default_value=(.53,.43,.14,1);l.new(mix.outputs[0],b.inputs['Base Color']);l.new(im.outputs['Color'],b.inputs['Emission Color']);em=n.new('ShaderNodeMath');em.name='1431 actual graphic emission only';em.operation='MULTIPLY';l.new(bw.outputs[0],em.inputs[0]);em.inputs[1].default_value=0.;l.new(em.outputs[0],b.inputs['Emission Strength'])
 me=bpy.data.meshes.new(f'1431 measured directory {j} cabinet');me.from_pydata(xyz(np.r_[P,B]),[],faces);me.update();ob=bpy.data.objects.new(f'1431 measured directory {j}',me);bpy.context.collection.objects.link(ob);me.materials.append(front);me.materials.append(metal);uv=me.uv_layers.new(name='1431 front coordinates');uvs={0:(0,1),1:(1,1),2:(1,0),3:(0,0)}
 for f in me.polygons:
  f.material_index=0 if f.index==0 else 1
  if f.index==0:
   for li in f.loop_indices:uv.data[li].uv=uvs[me.loops[li].vertex_index]
 bevel=ob.modifiers.new('1431 estimated cabinet edge bevel','BEVEL');bevel.width=.008;bevel.segments=2;bevel.affect='EDGES';bevel.material=1;ob.hide_render=True;objects.append(ob);mats.append(em)
 # Actual lower base hidden on 03, so use modest dark continuation down
 # to preceding estimated ground only if needed. No fake texture below.
 C=P[2:4].mean(0);g=gy(C[0],C[2]);gap=float(C[1]-g)
 if .035<gap<.36:
  bottom=np.array([P[3],P[2],B[2],B[3]]);under=bottom.copy();under[:,1]=g-.025
  me=bpy.data.meshes.new(f'1431 inferred directory {j} foot');me.from_pydata(xyz(np.r_[bottom,under]),[],[(0,1,2,3),(0,4,5,1),(1,5,6,2),(2,6,7,3),(3,7,4,0),(7,6,5,4)]);me.update();base=bpy.data.objects.new(f'1431 inferred directory {j} plain foot',me);bpy.context.collection.objects.link(base);me.materials.append(metal);base.hide_render=True;objects.append(base)
 rows.append({'candidateAxis':j,'measuredTopWidthM':q['topWidthM'],'estimatedHeightM':q['estimatedFullHeightM'],'inferredCabinetDepthM':depth,'inferredFootGapM':gap,'physicalSourceGoldGraphicPixels':report['nativeGoldGraphicPixels'],'sourceGeometryReserveCameras':q['geometryReserveCameras'],'actualSceneNearbyLocalMeshes':len(a[j]['nearbyLocalMeshes'])})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);enabled=os.getenv('BUND_SOURCE_WAYFINDING','0')=='1'
 for ob in objects:ob.hide_render=not enabled;ob.hide_viewport=not enabled
 for e in mats:e.inputs[1].default_value={'day':0.,'dusk':1.6,'night':2.0}[m] if enabled else 0.
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1431-public.json').write_text(json.dumps({'constructedPanels':len(rows),'rows':rows,'limits':'Physical modeled cabinet from actual top plane, source observed graphic mask and approximate metal/lighting. Bottom foot/depth and absolute light output inferred; not scene-selected until actual render. No geometry if potential named directory duplicates detected.'},indent=2));print('1431 physical directory candidates',rows,flush=True)
