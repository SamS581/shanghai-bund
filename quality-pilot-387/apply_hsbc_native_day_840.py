"""Physical HSBC facade candidate. Correct the facade's visibly miscentered
width with bounds derived from the measured window axes in a full-width
frontal photograph. Replace the warped day projector with fixed atlas,
keeping measured columns and separate recess depth. Test before selection."""
import bpy, numpy as np, json, os
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'hsbc-native-day-838'
r=json.load(open(p/'hsbc-front-646/portico-fit-647-private.json'));a=json.load(open(d/'atlas-838-report.json'));b=json.load(open(d/'recess-839-report.json'))
C=np.array(r['centerXZ']);ang=np.deg2rad(r['eastNormalAngleDeg']);E=Vector((np.cos(ang),-np.sin(ang),0));N=Vector((np.sin(ang),np.cos(ang),0));O=Vector((C[0],-C[1],0))
atlas=bpy.data.images.load(str(d/'flank-native-day-838-rgba.png'),check_existing=True);recess=bpy.data.images.load(str(d/'recess-native-day-839-rgba.png'),check_existing=True)
atlas.pack();recess.pack()
# Metric plane bounds from the 2021 full-width calibrated source. Existing
# north end stops 10 m short of the photo; south end extends 8 m too far.
left=-41.85;right=43.35;oldleft=-49.8;oldright=33.41;fixed=10.6
def corrected(t):
 if t<-fixed:return -fixed+(t+fixed)*(left+fixed)/(oldleft+fixed)
 if t>fixed:return fixed+(t-fixed)*(right-fixed)/(oldright-fixed)
 return t
report={'geometry':[],'materials':[],'oldFacadeBoundsM':[oldleft,oldright],'candidateBoundsM':[left,right],'source':'Measured flank-window axes plus 2021 full-width frontal silhouette; upper storey edge extrapolation.'}
def patch_mat(old,name,image,extent,frontOnly=True):
 ma=old.copy();ma.name=name;m=ma.node_tree;n=m.nodes;l=m.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prev=out.inputs['Surface'].links[0].from_socket
 # Eliminate the older conflicting daytime camera projection on affected faces.
 for q in n:
  if q.type=='VALUE' and q.name in ('603 observed day architecture toggle','627 observed lower day architecture toggle'):
   q.name='840 suppressed old warped day projection';q.outputs[0].default_value=0
 def val(op,x,y):
  q=n.new('ShaderNodeMath');q.operation=op
  for i,v in enumerate([x,y]):
   if isinstance(v,(float,int)):q.inputs[i].default_value=v
   else:l.new(v,q.inputs[i])
  return q.outputs[0]
 def dot(sock,v):
  q=n.new('ShaderNodeVectorMath');q.operation='DOT_PRODUCT';l.new(sock,q.inputs[0]);q.inputs[1].default_value=v;return q.outputs['Value']
 geo=n.new('ShaderNodeNewGeometry');s=n.new('ShaderNodeVectorMath');s.operation='SUBTRACT';l.new(geo.outputs['Position'],s.inputs[0]);s.inputs[1].default_value=O
 t=dot(s.outputs[0],N);sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);c=n.new('ShaderNodeCombineXYZ')
 n0,n1,y0,y1=extent;l.new(val('DIVIDE',val('SUBTRACT',t,n0),n1-n0),c.inputs[0]);l.new(val('DIVIDE',val('SUBTRACT',sep.outputs['Z'],y0),y1-y0),c.inputs[1])
 tx=n.new('ShaderNodeTexImage');tx.image=image;tx.extension='CLIP';tx.interpolation='Linear';l.new(c.outputs[0],tx.inputs[0])
 mode=n.new('ShaderNodeValue');mode.name='840 native day fixed facade';mode.outputs[0].default_value=0
 w=val('MULTIPLY',tx.outputs['Alpha'],mode.outputs[0])
 if frontOnly:
  # Restrict to east facing masonry; no photo on sidewalls/roof.
  w=val('MULTIPLY',w,val('GREATER_THAN',val('ABSOLUTE',dot(geo.outputs['True Normal'],E),0),.75))
  e=dot(s.outputs[0],E);w=val('MULTIPLY',w,val('GREATER_THAN',e,-3.0))
 em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1;l.new(tx.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prev,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],out.inputs['Surface']);return ma
for part in range(4):
 o=bpy.data.objects[f'landmark 178407325 part {part}'];M=o.matrix_world;inv=M.inverted();count=0
 for v in o.data.vertices:
  q=M@v.co;t=(q-O).dot(N);nt=corrected(t)
  if abs(nt-t)>.0001:v.co=inv@(q+N*(nt-t));count+=1
 o.data.update();report['geometry'].append({'object':o.name,'adjustedVertices':count})
 if part not in (0,1,3):continue
 for j,ma in enumerate(list(o.data.materials)):
  if not ma or not ma.use_nodes:continue
  o.data.materials[j]=patch_mat(ma,'840 fixed flank '+o.name+' '+str(j),atlas,a['extentAlongHeightM'])
  report['materials'].append(o.data.materials[j].name)
for o in bpy.data.objects:
 if o.type!='MESH' or not o.name.startswith('landmark 178407325 part 650 '):continue
 if 'modeled recessed back wall' not in o.name and ' bay ' not in o.name:continue
 for j,ma in enumerate(list(o.data.materials)):
  if not ma or not ma.use_nodes:continue
  o.data.materials[j]=patch_mat(ma,'840 native recessed '+o.name+' '+str(j),recess,b['extentAlongHeightM'],False);report['materials'].append(o.data.materials[j].name)
(d/'scene-840-report.json').write_text(json.dumps(report,indent=2));print('840 corrected fixed HSBC facade',len(report['materials']),report['geometry'],flush=True)
exec(compile((p/"apply_hsbc_six_columns_843.py").read_text(),"843 source-anchored paired shafts","exec"),{"__name__":"__main__"})
exec(compile((p/"recess_hsbc_duplicate_shell_847.py").read_text(),"847 keep generic shell behind actual columns","exec"),{"__name__":"__main__"})
