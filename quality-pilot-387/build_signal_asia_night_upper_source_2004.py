"""Conservative licensed frontal nighttime source appearance on the actual
mapped Asia Building east wall and its existing 3D relief. No backdrop.
Siyuwj, The Bund at night, 2019-10-17 12.jpg, CC BY-SA 4.0.
https://commons.wikimedia.org/wiki/File:The_Bund_at_night,_2019-10-17_12.jpg
The rectified crop remains CC BY-SA 4.0; exact contemporary lighting is not claimed."""
import bpy,numpy as np,json,hashlib
from pathlib import Path
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967'
def build(strength=.82,span=9.2,registered=False):
 d=json.load(open(R/'heritage-front-material-audit-private.json'));f=d['1651 178410323 wall2 observed dusk atlas']['faces'][0];p=np.array(f['vertices']);a=p[0];b=p[1];t=b-a;t[2]=0;length=np.linalg.norm(t);t/=length;n=np.array(f['normal']);top=p[2,2];bottom=top-span
 o=bpy.data.objects['1651 Asia and Club licensed reference geometry'];m=o.data;V=np.asarray([tuple(o.matrix_world@x.co)for x in m.vertices]);F=[list(f.vertices)for f in m.polygons]
 def digest():return hashlib.sha256(np.asarray([tuple(o.matrix_world@v.co)for v in m.vertices],dtype='<f4').tobytes()+np.asarray([k for f in m.polygons for k in f.vertices],dtype='<i4').tobytes()).hexdigest()
 before=digest();im=bpy.data.images.load(str(R/'heritage-night-public-references'/('asia-upper-night-registered.png' if registered else 'asia-upper-night-rectified.png')),check_existing=True);im.pack();matidx={};faces=[]
 for face in m.polygons:
  P=V[list(face.vertices)];center=P.mean(0);old=m.materials[face.material_index];nm=old.name.lower()
  if not any(k in nm for k in ('limestone','stone trim','wall2 observed dusk atlas','dark window','window sash')):continue
  if face.index not in (4,5):
   u=(center-a)@t/length;depth=(center-a)@n
   if not (-.015<=u<=1.015 and -1.5<=depth<=2.8 and bottom-.5<=center[2]<=top+.3):continue
  if not old.use_nodes:continue
  key=old.name
  if key not in matidx:
   mat=old.copy();mat.name='2004 Asia upper licensed night appearance '+key;nt=mat.node_tree;N,L=nt.nodes,nt.links;out=next(q for q in N if q.type=='OUTPUT_MATERIAL' and q.is_active_output);prior=out.inputs['Surface'].links[0].from_socket
   geo=N.new('ShaderNodeNewGeometry');sub=N.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';sub.inputs[1].default_value=tuple(a);L.new(geo.outputs['Position'],sub.inputs[0]);dot=N.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=tuple(t);L.new(sub.outputs['Vector'],dot.inputs[0]);U=N.new('ShaderNodeMath');U.operation='DIVIDE';U.inputs[1].default_value=float(length);L.new(dot.outputs['Value'],U.inputs[0]);sep=N.new('ShaderNodeSeparateXYZ');L.new(geo.outputs['Position'],sep.inputs['Vector']);v0=N.new('ShaderNodeMath');v0.operation='SUBTRACT';v0.inputs[1].default_value=float(bottom);L.new(sep.outputs['Z'],v0.inputs[0]);VV=N.new('ShaderNodeMath');VV.operation='DIVIDE';VV.inputs[1].default_value=span;L.new(v0.outputs[0],VV.inputs[0]);comb=N.new('ShaderNodeCombineXYZ');L.new(U.outputs[0],comb.inputs['X']);L.new(VV.outputs[0],comb.inputs['Y'])
   tex=N.new('ShaderNodeTexImage');tex.image=im;tex.extension='EXTEND';L.new(comb.outputs['Vector'],tex.inputs['Vector'])
   # Smooth mask inset in source coordinates, no source material off actual upper east wall
   def edge(sock):
    ramp=N.new('ShaderNodeValToRGB');es=ramp.color_ramp.elements;es[0].position=0;es[0].color=(0,0,0,1);es[1].position=1;es[1].color=(0,0,0,1);es.new(.026).color=(1,1,1,1);es.new(.974).color=(1,1,1,1);L.new(sock,ramp.inputs['Fac']);return ramp.outputs['Color']
   u=edge(U.outputs[0]);v=edge(VV.outputs[0]);mul=N.new('ShaderNodeMath');mul.operation='MULTIPLY';L.new(u,mul.inputs[0]);L.new(v,mul.inputs[1]);gate=N.new('ShaderNodeVectorMath');gate.operation='DOT_PRODUCT';gate.inputs[1].default_value=tuple(n);L.new(geo.outputs['Normal'],gate.inputs[0]);norm=N.new('ShaderNodeMapRange');norm.clamp=True;norm.inputs['From Min'].default_value=.10;norm.inputs['From Max'].default_value=.75;L.new(gate.outputs['Value'],norm.inputs['Value'])
   mult=N.new('ShaderNodeMath');mult.operation='MULTIPLY';L.new(mul.outputs[0],mult.inputs[0]);L.new(norm.outputs['Result'],mult.inputs[1]);factor=N.new('ShaderNodeMath');factor.operation='MULTIPLY';L.new(mult.outputs[0],factor.inputs[0]);factor.inputs[1].default_value=strength
   em=N.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;L.new(tex.outputs['Color'],em.inputs['Color']);mix=N.new('ShaderNodeMixShader');L.new(factor.outputs[0],mix.inputs[0]);L.new(prior,mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);m.materials.append(mat);matidx[key]=len(m.materials)-1
  face.material_index=matidx[key];faces.append(face.index)
 m.update();assert before==digest()
 return dict(affectedPhysicalFaces=len(faces),sourceMaterialCopies=len(matidx),geometrySHA256=before,physicalWidthM=float(length),upperBandHeightM=span,limits='Source frontal 2019 upper façade, rectified and projected on existing physical mapped wall and relief; date/lighting and alignment approximate, unsupported surfaces retain prior material, no geometry change.')
