"""Actual scene ray identities at visually problematic regions in prior
endpoint render, matched reserved source camera. Diagnose projected lamp
glow, distorted skyline, generic blocks; no geometry or material changes."""
import bpy,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_route_radiance_527.py').read_text();exec(compile(src.split('\nargs=sys.argv')[0],'route_quality_shared','exec'));exec(compile((p/'smooth_route_sky_nodes_766.py').read_text(),'sky766','exec'));exec(compile((p/'apply_east_day_transfer_804.py').read_text(),'day804','exec'));dayState=install_day_proxy_804()
V={q['name']:q for q in json.load(open(p/'endpoint-native-1044/views-1044-private.json')) if q['role']=='holdout'}
# Image coordinates inspected on the actual 700 x 425 base 1054 frame.
groups={'north-holdout--195.41':{'giantBakedWarmLamp':[(501,180),(496,187),(507,174),(486,175),(515,183)],'brokenCrown':[(269,44),(282,54),(261,69)],'distortedTwinTowers':[(333,94),(373,94),(420,100),(450,90)],'genericLowerBlock':[(330,166),(355,177),(385,174),(413,180)],'skyHole':[(422,135),(455,139),(459,112)]},'south-holdout-281.92':{'genericRightCity':[(490,129),(550,135),(612,145),(650,159)],'projectedDistantLights':[(153,183),(171,185),(203,185)],'southernHighRise':[(296,89),(343,82),(412,65)]}}
rows=[]
for k,regions in groups.items():
 q=V[k];mode_setup('dusk');apply_optional_mode('dusk',enable_near=True,enable_day_ground=True);toggle_day_proxy_804(dayState,False);set_route_sky_766(float(q['C'][2]),'dusk',True);bpy.app.driver_namespace['apply_selected_923']('dusk');bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();C=np.asarray(q['C'])
 for name,points in regions.items():
  for px,py in points:
   ray=np.array([(2*px+.5-700)/q['F'],(2*py+.5-425)/q['F'],1.])@np.asarray(q['R']);ray/=np.linalg.norm(ray);ok,loc,n,fi,ob,matrix=s.ray_cast(dg,M@Vector(C),M@Vector(ray),distance=4000.)
   material_name=None
   if ok and ob and ob.type=='MESH' and 0<=fi<len(ob.data.polygons):
    mi=ob.data.polygons[fi].material_index
    if mi<len(ob.data.materials) and ob.data.materials[mi]:material_name=ob.data.materials[mi].name
   row={'case':k,'region':name,'imagePixel700x425':[px,py],'hit':bool(ok),'object':ob.name if ok else None,'faceIndex':fi if ok else None,'material':material_name,'worldM':[float(loc.x),float(loc.z),float(-loc.y)] if ok else None}
   rows.append(row);print(row,flush=True)
(p/'endpoint-surface-1052/actual-render-layer-audit-1072-private.json').write_text(json.dumps(rows,indent=2))
from collections import Counter
summary={}
for row in rows:
 key=row['case']+' '+row['region'];summary.setdefault(key,[]).append((row['object'],row['material']))
(p/'endpoint-surface-1052/actual-render-layer-audit-1072-public.json').write_text(json.dumps({'groups':{k:[{'object':a,'material':b,'sampleCount':n} for (a,b),n in Counter(v).most_common()] for k,v in summary.items()},'limits':'Fixed visually selected sample rays after exact selected scene dusk mode, not surface color attribution or full visibility proof. Transparent shader may allow other layers to affect visible color.'},indent=2))
# Inspect actual 463 shader once to identify source masks and prevent another
# blind material tweak. Export exact packed image bytes only from affected
# materials, no unrelated source assets.
dest=p/'north-context-1016'/'legacy-projection-1072';dest.mkdir(exist_ok=True)
materials=[];saved={}
for ma in bpy.data.materials:
 if not ma.use_nodes or not (ma.node_tree.nodes.get('Northern observed dusk toggle 463') or ma.name.startswith(('fixed north native far-city radiance','fixed south native far-city radiance'))):continue
 nr=ma.node_tree.nodes;lr=ma.node_tree.links;nrows=[]
 for node in nr:
  row={'name':node.name,'type':node.type}
  vals={}
  for inp in node.inputs:
   if inp.is_linked:continue
   if hasattr(inp,'default_value'):
    v=inp.default_value
    if isinstance(v,(float,int,str,bool)):vals[inp.name]=v
    else:
     try:vals[inp.name]=list(v)
     except TypeError:pass
  row['unlinkedInputs']=vals
  if node.type=='TEX_IMAGE' and node.image:
   im=node.image;row['imageName']=im.name;row['size']=list(im.size);row['filepath']=im.filepath
   if im.name not in saved and im.packed_file and im.size[0]>64 and im.size[1]>64:
    data=bytes(im.packed_file.data)
    if len(data)<25000000:
     path=dest/(str(len(saved))+'-packed-private.bin');path.write_bytes(data);saved[im.name]={'filename':path.name,'size':len(data),'dimensions':list(im.size),'format':im.file_format,'colorSpace':im.colorspace_settings.name}
  nrows.append(row)
 materials.append({'material':ma.name,'nodes':nrows,'links':[{'sourceNode':l.from_node.name,'sourceSocket':l.from_socket.name,'destNode':l.to_node.name,'destSocket':l.to_socket.name} for l in lr]})
(dest/'projection-1072-private.json').write_text(json.dumps({'materials':materials,'packedImages':saved,'limits':'Exact selected scene legacy projected material node and image inventory. No source modifications or sharing.'},indent=2))
print('1072 legacy projection materials',len(materials),'packed images',len(saved),flush=True)

# Export actual culprit mesh and exact UVs/indices to permit geometry-based cleanup.
for direction in ('north','south'):
 ob=bpy.data.objects.get('fixed longitudinal city '+direction)
 if not ob or ob.type!='MESH':continue
 me=ob.data;world=np.array([ob.matrix_world@v.co for v in me.vertices],dtype='f4');world=world[:,[0,2,1]]*[1,1,-1];me.calc_loop_triangles();T=np.asarray([q.vertices[:] for q in me.loop_triangles],dtype='i4');L=np.asarray([q.loops[:] for q in me.loop_triangles],dtype='i4');UV={q.name:np.array([v.uv[:] for v in q.data],dtype='f4') for q in me.uv_layers};np.savez_compressed(dest/(direction+'-actual-radiance-mesh-1072-private.npz'),world=world,T=T,loops=L,**{'uv_'+k:v for k,v in UV.items()});print('1072 actual radiance mesh',direction,len(world),len(T),list(UV),flush=True)
