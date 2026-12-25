"""Real overcast source-informed physically shaded Magnolia curtain wall.
Use the existing independently tested solid footprint/envelope. Actual
2024 close CC0 source #8 gives dark blue-grey glass and contrasting floor
ribs, with 2022/2024 other views confirming morphology. Metric floor pitch
from architect, mullion/rib dimensions estimated, no day LED emission or
source billboard. Optional corrected DAY projector blend only if explicitly
enabled for comparison. Night and dusk preserved.
"""
import bpy,json,numpy as np,os
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-day-magnolia-1154';r=json.load(open(d/'day-morphology-1155-public.json'));G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'))[85];o=bpy.data.objects[G['object']];assert o.type=='MESH' and len(o.data.vertices)==len(G['V']);o.data=o.data.copy();me=o.data;world=np.array([(o.matrix_world@v.co)[:] for v in me.vertices]);bottom=float(world[:,2].min());pitch=float(r['nominalFloorPitchM']);assert world[:,2].max()-bottom>310
pal=next(q for q in r['rows'] if q['sourceIndex']==8)
def lin(v):
 a=np.asarray(v);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
glass=np.clip(lin(pal['medianRGB'])*.92,.015,.45);dark=np.clip(lin(pal['darkComponentRGB'])*1.15,.012,.20);silver=np.clip(lin(pal['lightComponentRGB'])*.80,.03,.60)
mat=bpy.data.materials.new('1156 overcast source-informed physical curtain wall');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output')
b.inputs['Metallic'].default_value=.32;b.inputs['Roughness'].default_value=.24;b.inputs['IOR'].default_value=1.47
uv=me.uv_layers.new(name='1156 metric façade')
def scalar(op,a,c=0.):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate((a,c)):
  if isinstance(v,(float,int,np.floating,np.integer)):q.inputs[i].default_value=float(v)
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
def mix(a,c,f):
 q=n.new('ShaderNodeMixRGB');l.new(f,q.inputs[0])
 for i,v in enumerate((a,c),1):
  if isinstance(v,(tuple,list,np.ndarray)):q.inputs[i].default_value=(*v,1) if len(v)==3 else v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;sep=n.new('ShaderNodeSeparateXYZ');l.new(t.outputs[0],sep.inputs[0]);X=sep.outputs['X'];Y=sep.outputs['Y'];row=scalar('DIVIDE',scalar('SUBTRACT',Y,bottom),pitch);col=scalar('DIVIDE',X,1.75);fractR=scalar('FRACT',row);fractC=scalar('FRACT',col)
# Dark continuous spandrel and narrow projecting metal stringcourse. The
# physical dimensions are morphology-informed estimates, not a detail survey.
spandrel=scalar('LESS_THAN',fractR,.19);rib=scalar('MULTIPLY',scalar('GREATER_THAN',fractR,.19),scalar('LESS_THAN',fractR,.255));mullion=scalar('LESS_THAN',fractC,.075)
# Slight pane variation deterministic by metric row/column, no false noise
# texture or synthetic advertising. Real sky illumination supplies reflection.
coord=n.new('ShaderNodeCombineXYZ');l.new(scalar('FLOOR',row),coord.inputs['X']);l.new(scalar('FLOOR',col),coord.inputs['Y']);coord.inputs['Z'].default_value=85.;rnd=n.new('ShaderNodeTexWhiteNoise');l.new(coord.outputs[0],rnd.inputs['Vector']);pcolor=mix(glass*.82,np.clip(glass*1.18,0,1),rnd.outputs['Value']);color=mix(pcolor,dark,scalar('MAXIMUM',spandrel,mullion));color=mix(color,silver,rib);l.new(color,b.inputs['Base Color'])
rough=scalar('ADD',.22,scalar('MULTIPLY',scalar('MAXIMUM',rib,spandrel),.17));l.new(rough,b.inputs['Roughness']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.42;bump.inputs['Distance'].default_value=.045;l.new(scalar('MAXIMUM',rib,scalar('MULTIPLY',mullion,.45)),bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
photo=os.getenv('BUND_MAGNOLIA_DAY_PHOTO')=='1'
if photo:
 q=n.new('ShaderNodeGroup');q.node_tree=bpy.data.node_groups['403 exact source visibility north-day-472'];em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(q.outputs['Observed radiance'],em.inputs[0]);w=scalar('MULTIPLY',q.outputs['Supported weight'],.70);mx=n.new('ShaderNodeMixShader');l.new(w,mx.inputs[0]);l.new(b.outputs[0],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Surface'])
# Face projections from actual solid perimeter. Global sorted arc offsets
# preserve bay indexing across adjacent edges (approximate at irregular
# junctions); horizontal floor position is absolute and consistent.
center=world[:,:2].mean(0);edges=[]
for poly in me.polygons:
 vv=world[list(poly.vertices)]
 if np.ptp(vv[:,2])<20:continue
 pair=max(((np.linalg.norm(a[:2]-c[:2]),a,c) for a in vv for c in vv),key=lambda x:x[0])
 L,a,c=pair
 if L<.4:continue
 mid=(a[:2]+c[:2])/2;theta=float(np.arctan2(*(mid-center)[::-1]));tang=(c[:2]-a[:2])/L
 if np.dot(tang,np.array([-np.sin(theta),np.cos(theta)]))<0:a,c=c,a;tang=-tang
 edges.append((theta,poly.index,L,a[:2],tang))
edges.sort();offset=0.;old=[q.material_index for q in me.polygons];new=old.copy();mi=len(me.materials);me.materials.append(mat)
for _,idx,L,a,tang in edges:
 poly=me.polygons[idx]
 for li in poly.loop_indices:
  v=world[me.loops[li].vertex_index];uv.data[li].uv=(float(offset+np.dot(v[:2]-a,tang)),float(v[2]))
 new[idx]=mi;offset+=L
assert len(edges)>=8
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);me.polygons.foreach_set('material_index',new if mode=='day' else old);me.update()
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'object':o.name,'faces':len(edges),'nominalFloorPitchM':pitch,'estimatedMullionPitchM':1.75,'estimatedSpandrelFraction':.19,'estimatedRibFraction':.065,'approxFacadePerimeterM':offset,'overcastSourceRGB':pal['medianRGB'],'physicalGlassLinear':glass.tolist(),'physicalDarkLinear':dark.tolist(),'physicalSilverLinear':silver.tolist(),'correctedDayPhotoBlend':photo,'limits':'Licensed source morphology plus physically shaded blue-grey curtain wall. Exact glass BRDF, bay dimensions and rear surfaces not surveyed. No changed geometry, night or dusk. Actual independent and eye-height tests required.'};(d/'scene-1156-public.json').write_text(json.dumps(rep,indent=2));print('1156 physical day Magnolia',rep,flush=True)
