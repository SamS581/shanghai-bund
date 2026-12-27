"""Physical north path extension: existing six source-native PBR granite atlases and
metric slab UVs, training-measured periodic dark bands. Preserve actual geometry.
Only 58m source-supported interval, outside it retain previous material.
"""
import bpy,json,numpy as np,time,hashlib,shutil
from pathlib import Path
from mathutils import Vector
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-reintegrated-context-1941';O=J/'signal-north-paving-1950';O.mkdir(exist_ok=True)
R=json.load(open(J/'signal-north-pavement-audit-1943/north-paving-band-period-public.json'));F=json.load(open(J/'signal-north-pavement-audit-1943/north-paving-contrast-fit-public.json'));assert F['selectedForTrial'];R.update(dict(zip(['periodM','phaseM','medianSlopeSouthPerAcross','inferredBandWidthM'],F['joint']['parameters'])));Q=json.load(open(A/'north-context-reserve57-public.json'));s=bpy.context.scene;c=s.camera;ob=bpy.data.objects['1656 upper path scoped to fitted landward edge'];template=bpy.data.materials['1811 native granite slab material']
def w(p):return Vector((p[0],-p[2],p[1]))
def geo():
 m=ob.data;v=np.asarray([tuple(ob.matrix_world@q.co)for q in m.vertices],dtype='<f4');f=np.asarray([j for p in m.polygons for j in p.vertices],dtype='<i4');return hashlib.sha256(v.tobytes()+f.tobytes()).hexdigest()
r={'limits':'Original raised walk geometry intact. Copy previously source-validated six packed native granite reflectance/roughness/microheight atlases, metric .61m longitudinal by1.20m cross slabs; dark band period/phase/width fitted from equalized world ground samples; three training-station crosschecks positive. No survey. Source57 excluded local fit. Only 58m measured-neighborhood interval replaces older generic material.','originalGeometrySHA256':geo(),'views':[],'periodM':R['periodM'],'phaseM':R['phaseM'],'bandWidthM':R['inferredBandWidthM']}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def render(name):
 s.render.filepath=str(O/(name+'.png'));t=time.time();bpy.ops.render.render(write_still=True);r['views'].append({'view':name,'seconds':time.time()-t});(O/'north-native-paving-public.json').write_text(json.dumps(r,indent=2))
def eye_pose():
 xz=np.array([192.,504.]);inv=ob.matrix_world.inverted();ok,p,n,ix=ob.ray_cast(inv@w([xz[0],9,xz[1]]),inv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok,(xz,'no raised path')
 y=float((ob.matrix_world@p).z)+1.65;C=np.array([xz[0],y,xz[1]]);target=C+np.array([-.50*25,.3,-.86*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;r['eyeXYZ']=C.tolist()
def source_pose():
 c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W']
# Existing exact source camera raw render of selected context and updated tower material.
shutil.copy2(J/'signal-north-canopy-render-1947/source57-candidate.png',O/'source57-baseline.png')
origin=np.asarray(R['originXZ']);along=np.asarray(R['alongXZ']);across=np.asarray(R['acrossXZ']);V=np.array([tuple(ob.matrix_world@q.co)for q in ob.data.vertices]);XZ=np.stack([V[:,0],-V[:,1]],1);Aq=(XZ-origin)@along;Dq=(XZ-origin)@across
uv=ob.data.uv_layers.new(name='1950 northern metric coordinates');val=[]
for lp in ob.data.loops:val.extend([Aq[lp.vertex_index],Dq[lp.vertex_index]])
uv.data.foreach_set('uv',np.asarray(val,dtype=np.float32))
m=template.copy();m.name='1950 physical source-native granite north crossvalidated bands';N=m.node_tree.nodes;L=m.node_tree.links
for node in N:
 if node.type=='UVMAP' and node.uv_map=='1811 slab metric coordinates':node.uv_map=uv.name
# Original 1811 same dark-band node controls albedo, roughness and micro-height atlas mix.
# Find the mix whose two color inputs are the actual light/dark native albedo image nodes.
targets=[q for q in N if q.type=='MIX_RGB' and q.inputs[1].is_linked and q.inputs[2].is_linked and q.inputs[1].links[0].from_node.type=='TEX_IMAGE' and q.inputs[2].links[0].from_node.type=='TEX_IMAGE']
albedo=next(q for q in targets if 'albedo' in q.inputs[1].links[0].from_node.image.name.lower())
old=albedo.inputs[0].links[0].from_socket
links=list(old.links);assert len(links)>=3,[(q.to_node.name,q.to_socket.name)for q in links]
def op(k,a,b=0):
 q=N.new('ShaderNodeMath');q.operation=k
 for i,v in enumerate((a,b)):
  if isinstance(v,(int,float,np.floating)):q.inputs[i].default_value=float(v)
  else:L.new(v,q.inputs[i])
 return q.outputs[0]
uvn=N.new('ShaderNodeUVMap');uvn.uv_map=uv.name;sep=N.new('ShaderNodeSeparateXYZ');L.new(uvn.outputs[0],sep.inputs[0]);u,v=sep.outputs['X'],sep.outputs['Y'];p=float(R['periodM']);phase=float(R['phaseM']);slope=float(R['medianSlopeSouthPerAcross']);u0=op('SUBTRACT',op('SUBTRACT',u,op('MULTIPLY',v,slope)),phase);q=op('SUBTRACT',op('FLOORED_MODULO',op('ADD',u0,p/2),p),p/2);band=op('LESS_THAN',op('ABSOLUTE',q),float(R['inferredBandWidthM'])/2)
for a in links:
 target=a.to_socket;L.remove(a);L.new(band,target)
b=next(x for x in N if x.type=='BSDF_PRINCIPLED');prior=b.inputs['Base Color'].links[0].from_socket;ton=N.new('ShaderNodeVectorMath');ton.operation='MULTIPLY';ton.name='1950 training-derived color tone';ton.inputs[1].default_value=tuple(json.load(open(J/'signal-north-paving-tone-1948/training-paving-tone-public.json'))['boundedLinearBaseColorMultiplier']);L.new(prior,ton.inputs[0]);L.new(ton.outputs[0],b.inputs['Base Color']);
ob.data.materials.append(m);idx=len(ob.data.materials)-1;count=0;area=0
for poly in ob.data.polygons:
 ids=list(poly.vertices);q=float(Aq[ids].mean());z=float(XZ[ids,1].mean())
 if -29<=q<=29 and z<548.5:poly.material_index=idx;count+=1;area+=poly.area
assert count>50,count
r['physicalFacesReassigned']=count;r['surfaceAreaM2']=float(area);r['scopeLongitudinalM']=[-29,29];r['sameGeometrySHA256']=geo();assert r['sameGeometrySHA256']==r['originalGeometrySHA256'];r['relinkedBandConsumers']=len(links)
bpy.context.view_layer.update();source_pose();render('source57-candidate');eye_pose();render('eye-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-native-paving-1950.blend'))
