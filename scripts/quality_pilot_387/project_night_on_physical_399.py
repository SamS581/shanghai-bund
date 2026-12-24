"""Night alternative: project actual calibrated photographic radiance onto
existing mapped buildings and real 3D landmark geometry, rather than moving
a source depth image across the entire route. Unseen surfaces retain physical
materials and estimated window illumination. Test novel viewpoints."""
import bpy,json,numpy as np
from pathlib import Path
root=Path.cwd();out=root/'quality-pilot-387';cal=json.load(open(out/'assets/night/physical-calibration-396.json'))['sources'][0];C=np.asarray(cal['cameraWorldM']);R=np.asarray(cal['rotationWorldToCamera']);K=cal['focalPxAt1200'];cx,cy=cal['principalAt1200'];W,H=cal['calibrationSize']
photo=bpy.data.images.load(str(out/'native-night-396/night-color.png'),check_existing=True)
# Hide single-depth image; existing explicit 3D city returns.
for o in bpy.data.objects:
 if o.name.startswith(('fixed source-material far skyline','fixed longitudinal city')):o.hide_render=True
city=[o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith(('solid east context','measured pearlLandmark','measured upperLandmarks','measured eastFacadeLandmarks','Shanghai Tower physical','SWFC physical','Jin Mao physical','Pearl support'))]
materials={}
def scalar(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for i,v in enumerate([a,b]):
  if isinstance(v,(float,int)):q.inputs[i].default_value=v
  else:l.new(v,q.inputs[i])
 return q.outputs[0]
for o in city:
 o.hide_render=False
 for i,oldmat in enumerate(o.data.materials):
  if not oldmat or not oldmat.use_nodes:continue
  if oldmat.name not in materials:
   ma=oldmat.copy();ma.name='night physical projection '+oldmat.name;materials[oldmat.name]=ma
   t=ma.node_tree;n=t.nodes;l=t.links;output=next(q for q in n if q.type=='OUTPUT_MATERIAL');base=output.inputs['Surface'].links[0].from_socket;bs=next((q for q in n if q.type=='BSDF_PRINCIPLED'),None)
   # Existing window relief shader can provide a restrained warm fallback
   # for surfaces outside photographic coverage.
   if bs and 'context' in oldmat.name:
    uvnode=n.new('ShaderNodeTexCoord');sep=n.new('ShaderNodeSeparateXYZ');l.new(uvnode.outputs['UV'],sep.inputs[0]);u=scalar(n,l,'FRACT',sep.outputs[0],0);v=scalar(n,l,'FRACT',sep.outputs[1],0);u0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',u,.18),scalar(n,l,'LESS_THAN',u,.82));v0=scalar(n,l,'MULTIPLY',scalar(n,l,'GREATER_THAN',v,.20),scalar(n,l,'LESS_THAN',v,.80));win=scalar(n,l,'MULTIPLY',u0,v0)
    no=n.new('ShaderNodeTexNoise');no.inputs['Scale'].default_value=.7;l.new(uvnode.outputs['Object'],no.inputs['Vector']);random=scalar(n,l,'GREATER_THAN',no.outputs['Fac'],.54);strength=scalar(n,l,'MULTIPLY',scalar(n,l,'MULTIPLY',win,random),.8);bs.inputs['Emission Color'].default_value=(.7,.52,.25,1);l.new(strength,bs.inputs['Emission Strength'])
   geo=n.new('ShaderNodeNewGeometry');diff=n.new('ShaderNodeVectorMath');diff.operation='SUBTRACT';l.new(geo.outputs['Position'],diff.inputs[0]);diff.inputs[1].default_value=(float(C[0]),float(-C[2]),float(C[1]))
   xyz=[]
   for row in R:
    dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(diff.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=(float(row[0]),float(-row[2]),float(row[1]));xyz.append(dot.outputs['Value'])
   zsafe=scalar(n,l,'MAXIMUM',xyz[2],.01);u=scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',xyz[0],zsafe),K/W),cx/W);v=scalar(n,l,'SUBTRACT',1.,scalar(n,l,'ADD',scalar(n,l,'MULTIPLY',scalar(n,l,'DIVIDE',xyz[1],zsafe),K/H),cy/H))
   uv=n.new('ShaderNodeCombineXYZ');l.new(u,uv.inputs[0]);l.new(v,uv.inputs[1]);im=n.new('ShaderNodeTexImage');im.image=photo;im.extension='CLIP';l.new(uv.outputs[0],im.inputs[0])
   normal=n.new('ShaderNodeVectorMath');normal.operation='NORMALIZE';l.new(diff.outputs[0],normal.inputs[0]);dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(normal.outputs[0],dot.inputs[0]);l.new(geo.outputs['Normal'],dot.inputs[1]);front=scalar(n,l,'LESS_THAN',dot.outputs['Value'],-.08)
   # Actual source silhouette and front-facing surface only. No inferred
   # visibility behind foreground; candidate expected to fail if incompatible.
   weight=scalar(n,l,'MULTIPLY',im.outputs['Alpha'],front);weight=scalar(n,l,'MULTIPLY',weight,.92)
   em=n.new('ShaderNodeEmission');em.inputs['Strength'].default_value=1.;l.new(im.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(weight,mix.inputs[0]);l.new(base,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);l.new(mix.outputs[0],output.inputs['Surface'])
  o.data.materials[i]=materials[oldmat.name]
(out/'physical-night399-report.json').write_text(json.dumps({'cityObjects':len(city),'materials':len(materials),'publicSource':cal['source'],'limits':'Projection onto actual mapped physical building shapes; source visibility only front faces and alpha, no depth-buffer occlusion gating yet. Inferred warm window fallback. Not selected without actual render.'},indent=2))
s=(out/'render_benchmark.py').read_text().replace("name=f'final-","name=f'physical399-").replace('benchmark-render-report.json','benchmark-physical399-report.json').replace('768,48','512,24')
# Ensure baseline mode switch cannot reactivate single-view skyline.
s=s.replace("pos=position(head,lateral);active=lighting(mode)","pos=position(head,lateral);active=lighting(mode);skyobj.hide_render=True\n for cityobj in city:cityobj.hide_render=False")
exec(compile(s,str(out/'render_benchmark.py'),'exec'))
