"""Remove hard source-emission patch by using fixed physical façade shader
with source-estimated reflectance and neutral-feathered relative detail.
Visible sign is modeled in 3D on observed face only, separately switchable.
Unknown exact albedo, sign extrusion and opposite faces remain inferred."""
import bpy,json,os,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-mapillary-1214/aia-day-1294';d=p/'relative-detail-1314';A=json.load(open(d/'relative-1314-public.json'));rows={q['face']:q for q in A['rows']};palette=A['trainingSourcePaletteSRGB'];freq=A['selectedBandRepeatCount'] or A['inferredFallbackBandCount'];gates=[];report=[];G0=json.load(open(p.parent/'lot91-1227/intermediate-tower-1260-private.json'));VV=np.asarray(G0['footprint'])
def lin(c):
 x=np.asarray(c);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
def sc(n,l,op,a,b=0):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,x in enumerate([a,b]):
  if isinstance(x,(int,float)):q.inputs[i].default_value=float(x)
  else:l.new(x,q.inputs[i])
 return q.outputs[0]
for ob in bpy.data.objects:
 if not ob.name.startswith('1263 mapped intermediate tower') or ob.type!='MESH':continue
 ob.data=ob.data.copy()
 for i,ma0 in enumerate(list(ob.data.materials)):
  if not ma0 or not ma0.use_nodes or not ma0.name.startswith('1263 mapped intermediate facade '):continue
  face=int(ma0.name.rsplit(' ',1)[-1].split('.')[0]);q=rows.get(face);ps=[f for f in ob.data.polygons if f.material_index==i]
  if not ps or any(len(f.vertices)!=4 for f in ps):continue
  m=ma0.copy();ob.data.materials[i]=m;m.name='1315 seamless AIA day '+str(face);n=m.node_tree.nodes;l=m.node_tree.links;o=next(z for z in n if z.type=='OUTPUT_MATERIAL');prior=o.inputs['Surface'].links[0].from_socket
  uv=n.new('ShaderNodeTexCoord');s=n.new('ShaderNodeSeparateXYZ');l.new(uv.outputs['UV'],s.inputs[0]);U,V=s.outputs['X'],s.outputs['Y'];L=float(np.linalg.norm(VV[(face+1)%len(VV)]-VV[face]))
  col=max(2,round(L/1.65));uf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',U,col));vf=sc(n,l,'FRACT',sc(n,l,'MULTIPLY',V,float(freq)));pat=sc(n,l,'MAXIMUM',sc(n,l,'LESS_THAN',uf,.045),sc(n,l,'MULTIPLY',sc(n,l,'LESS_THAN',vf,.055),.65))
  bs=n.new('ShaderNodeBsdfPrincipled');bs.inputs['Metallic'].default_value=.10;bs.inputs['Roughness'].default_value=.32;bs.inputs['IOR'].default_value=1.48;bs.inputs['Specular IOR Level'].default_value=.44
  # Estimated blue-gray reflectance, not absolute calibrated albedo.
  low=.72*lin(palette['dark'])+.28*lin(palette['mid']);high=.35*lin(palette['dark'])+.65*lin(palette['mid'])
  cc=n.new('ShaderNodeMixRGB');l.new(pat,cc.inputs[0]);cc.inputs[1].default_value=tuple(low*.91)+(1.,);cc.inputs[2].default_value=tuple(high*.94)+(1.,);l.new(cc.outputs[0],bs.inputs['Base Color'])
  if q:
   im=bpy.data.images.load(str(d/q['file']),check_existing=True);im.colorspace_settings.name='Non-Color';tx=n.new('ShaderNodeTexImage');tx.image=im;tx.extension='EXTEND';l.new(uv.outputs['UV'],tx.inputs[0]);scale=n.new('ShaderNodeVectorMath');scale.operation='SCALE';scale.inputs['Scale'].default_value=2.;l.new(tx.outputs['Color'],scale.inputs[0]);mul=n.new('ShaderNodeMixRGB');mul.blend_type='MULTIPLY';mul.inputs[0].default_value=1.;l.new(cc.outputs[0],mul.inputs[1]);l.new(scale.outputs[0],mul.inputs[2]);l.new(mul.outputs[0],bs.inputs['Base Color'])
  gate=n.new('ShaderNodeValue');gate.name='1315 native seamless day';gate.outputs[0].default_value=0.;mix=n.new('ShaderNodeMixShader');l.new(gate.outputs[0],mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(bs.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],o.inputs['Surface']);gates.append(gate);report.append({'face':face,'relativeSourceTexels':q['featheredTexels'] if q else 0})
assert len(gates)==12,len(gates)
# The actual AIA letters are visible near the upper edge of observed face11.
# Build world-anchored glyph polygons with true hole geometry; only one
# observed side. Dimensions fitted against training silhouettes in 1313.
R=json.load(open(p/'roof-sign-1313-private.json'));assert R['acceptedGeometryCandidate'];P=np.array(R['worldCornersM']);lft=P[3];right=P[2];X=right-lft;Y=P[0]-lft;N=np.cross(X,Y);N/=np.linalg.norm(N)
# Pick exterior normal with actual source camera position (same face).
q=next(z for z in json.load(open(p/'registration-1303-private.json')) if z['id']=='1917787306060604');NN=np.array(q['cameraWorldM'])-P.mean(0)
if N@NN<0:N=-N
mat=bpy.data.materials.new('1315 AIA sign white letters estimated coated finish');mat.use_nodes=True;bs=mat.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(.77,.79,.82,1);bs.inputs['Roughness'].default_value=.39;bs.inputs['Metallic'].default_value=.12;bs.inputs['Emission Strength'].default_value=0
verts=[];fs=[]
def bp(v):return (float(v[0]),float(-v[2]),float(v[1]))
def strip(poly):
 ix=len(verts);K=len(poly)
 for depth in [.16,.29]:
  for u,v in poly:verts.append(bp(lft+u*X+v*Y+depth*N))
 fs.extend([list(range(ix,ix+K))[::-1],list(range(ix+K,ix+2*K))])
 for j in range(K):fs.append([ix+j,ix+(j+1)%K,ix+K+(j+1)%K,ix+K+j])
def Aletter(start,width):
 def a(x,y):return (start+x*width,.03+y*.94)
 strip([a(0,0),a(.23,0),a(.62,1),a(.41,1)])
 strip([a(.77,0),a(1,0),a(.60,1),a(.39,1)])
 strip([a(.23,.31),a(.77,.31),a(.71,.47),a(.29,.47)])
Aletter(.015,.385);strip([(.45,.03),(.55,.03),(.55,.97),(.45,.97)]);Aletter(.60,.385)
me=bpy.data.meshes.new('1315 AIA observed sign visual letters');me.from_pydata(verts,[],fs);me.update();sign=bpy.data.objects.new('1315 AIA observed roof sign face11',me);bpy.context.collection.objects.link(sign);me.materials.append(mat)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);enabled=m=='day' and os.getenv('BUND_AIA_SEAMLESS','1')=='1'
 for g in gates:g.outputs[0].default_value=float(enabled)
 sign.hide_render=not (os.getenv('BUND_AIA_SIGN','0')=='1' and os.getenv('BUND_INTERMEDIATE_VISIBLE','1')=='1')
 # No observed night illumination on this face; do not invent emission.
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'scene-1315-public.json').write_text(json.dumps({'materials':report,'totalRelativeTexels':sum(r['relativeSourceTexels'] for r in report),'sourceBandRepeatCount':A['selectedBandRepeatCount'],'usedRepeatCount':freq,'signWidthHeightM':[R['signWidthM'],R['signHeightM']],'signFaces':len(fs),'signSourceFace':11,'limits':'Day-only relative native surface detail, physically shaded no camera-colored emission patch. Two-source sign geometry with approximate letter contours. No fabricated opposite-facing sign or measured night illumination claim.'},indent=2));print('1315 seamless physical candidate + sign',len(gates),len(fs),flush=True)
