"""Refine solid red veranda candidate after independent dusk showed all
windows incorrectly illuminated and overly flat/colorful. Actual training
window occupancy, measured clerestory control, source fixed projection
with foreground gating. Separate dusk native atlas, no heldout input."""
import bpy,json,numpy as np,math
from pathlib import Path
from mathutils import Vector
p=Path('quality-pilot-387');d=p/'south-red-facade-864';r=json.load(open(d/'manual-865-public.json'));rr=json.load(open(d/'roof-897-public.json'))['tracks'];assert rr['clerestoryLeft']['accepted']
C=np.array(r['lowerWindowPlaneCenterXZ']);E=np.array(r['eastNormalXZ']);T=np.array(r['alongAxisXZ'])
cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));tb=Vector((T[0],-T[1],0))
def W(e,t,y):return tuple(cb+eb*e+tb*t+Vector((0,0,y)))
def sc(n,l,op,a,b):
 q=n.new('ShaderNodeMath');q.operation=op
 for j,v in enumerate([a,b]):
  if isinstance(v,(int,float)):q.inputs[j].default_value=v
  else:l.new(v,q.inputs[j])
 return q.outputs[0]
def mat(name,col,rough=.65):
 m=bpy.data.materials.new('899 '+name);m.use_nodes=True;bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough;return m
slate=mat('dark clerestory slate',(.085,.095,.083),.72);trim=mat('muted roof metal strip',(.28,.30,.24),.45);glass=mat('clerestory dark glazing',(.025,.032,.028),.27)
objects=[]
def box(name,e0,e1,t0,t1,y0,y1,ma):
 V=[W(e,t,y) for y in (y0,y1) for e,t in [(e0,t0),(e1,t0),(e1,t1),(e0,t1)]]
 me=bpy.data.meshes.new('899 '+name);me.from_pydata(V,[],[(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]);me.update();o=bpy.data.objects.new('899 '+name,me);bpy.context.collection.objects.link(o);o.data.materials.append(ma);objects.append(o.name)
e,t,y=rr['clerestoryLeft']['facadeLocalEAlongHeightM'];t2=rr['clerestoryRight']['facadeLocalEAlongHeightM'][1]
# Right endpoint explicitly uncertain; inferred line along source roof strip.
box('solid raised clerestory backing',e-1.1,e-.03,t,t2,y-.37,y+.46,slate)
box('dark clerestory glass recess',e-.12,e+.015,t+.22,t2-.22,y-.20,y+.23,glass)
box('upper dark roof cap',e-1.24,e+.18,t-.25,t2+.25,y+.42,y+.58,slate)
for yy in [y-.22,y+.02,y+.30]:
 box('horizonal source roof bright strip',e+.016,e+.055,t+.03,t2-.03,yy-.023,yy+.023,trim)
for x in np.linspace(t+.30,t2-.30,13):box('clerestory divided window mullion',e+.016,e+.045,x-.035,x+.035,y-.22,y+.32,slate)
# Measured source brightness selects just three high-confidence veranda panes.
weights=json.load(open(d/'window-lighting-891-private.json'))['windows'];lit=0
base=bpy.data.materials['868 deep bronze window glazing'];b=base.node_tree.nodes.get('Principled BSDF');b.inputs['Emission Strength'].default_value=0.;b.inputs['Base Color'].default_value=(.033,.043,.043,1)
litNames=[]
for q in weights:
 o=bpy.data.objects.get(q['object'])
 if o is None:continue
 w=q['emissionWeight']
 if w<=0:continue
 m=base.copy();m.name='899 native warm window '+q['object'];bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Emission Strength'].default_value=w;bs.inputs['Emission Color'].default_value=(.82,.43,.11,1);o.data.materials[0]=m;lit+=1;litNames.append(o.name)
# Tone ordinary brick toward the actual observed source red, not uniform bright toy orange.
brick=bpy.data.materials['868 red brick masonry'];brick.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.24,.070,.036,1)
roof=bpy.data.materials['868 roof slate'];roof.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value=(.065,.075,.062,1)
# Native fixed source projection on physically authored visible surfaces.
rows={int(q['key'].split('-')[1]):q for q in json.load(open(d/'native-895/projection-898-private.json'))}
def B(x):return Vector((float(x[0]),float(-x[2]),float(x[1])))
affected=[]
for ma in list(bpy.data.materials):
 if not ma.use_nodes or not ma.name.startswith(('868 ','899 ')) or 'window timber' in ma.name:continue
 n=ma.node_tree.nodes;l=ma.node_tree.links;out=next(q for q in n if q.type=='OUTPUT_MATERIAL');prior=out.inputs['Surface'].links[0].from_socket;geo=n.new('ShaderNodeNewGeometry');sw=n.new('ShaderNodeValue');sw.name='899 native captured dusk';sw.outputs[0].default_value=0.
 def vo(op,a,v=None):
  q=n.new('ShaderNodeVectorMath');q.operation=op;l.new(a,q.inputs[0])
  if v is not None:
   if isinstance(v,Vector):q.inputs[1].default_value=v
   else:l.new(v,q.inputs[1])
  return q.outputs['Value'] if op=='DOT_PRODUCT' else q.outputs[0]
 # Fixed primary source251 on near-frontal body, fallback 230 and 260.
 for k in [260,230,251]:
  q=rows[k];C0=B(q['cameraWorldM']);R=np.array(q['rotationWorldToCamera']);delta=vo('SUBTRACT',geo.outputs['Position'],C0);X=vo('DOT_PRODUCT',delta,B(R[0]));Y=vo('DOT_PRODUCT',delta,B(R[1]));Z=vo('DOT_PRODUCT',delta,B(R[2]));den=sc(n,l,'MAXIMUM',Z,.01)
  uv=n.new('ShaderNodeCombineXYZ');l.new(sc(n,l,'ADD',.5,sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',X,den),q['focalPx']/q['imageSize'][0])),uv.inputs[0]);l.new(sc(n,l,'SUBTRACT',.5,sc(n,l,'MULTIPLY',sc(n,l,'DIVIDE',Y,den),q['focalPx']/q['imageSize'][1])),uv.inputs[1])
  im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/'native-895'/q['file']),check_existing=True);im.extension='CLIP';l.new(uv.outputs[0],im.inputs[0])
  fac=vo('DOT_PRODUCT',geo.outputs['True Normal'],vo('NORMALIZE',delta));gate=sc(n,l,'GREATER_THAN',sc(n,l,'MULTIPLY',fac,-1),.26)
  w=sc(n,l,'MULTIPLY',sc(n,l,'MULTIPLY',gate,im.outputs['Alpha']),sc(n,l,'MULTIPLY',sw.outputs[0],.72))
  em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);mix=n.new('ShaderNodeMixShader');l.new(w,mix.inputs[0]);l.new(prior,mix.inputs[1]);l.new(em.outputs[0],mix.inputs[2]);prior=mix.outputs[0]
 l.new(prior,out.inputs['Surface']);affected.append(ma.name)
rep={'observedLitWindows':lit,'litWindowNames':litNames,'additionalPhysicalRoofObjects':len(objects),'nativeProjectionMaterials':len(affected),'trainingPrimarySource':251,'roofLeftEndpointAccepted':True,'roofRightEndpointAccepted':False,'limits':'Actual capture-era lit window evidence and roof left control, inferred other roof outline. Dusk native projection may misalign at recesses; actual whole-photo tests required; no claim of selected scene.'}
(d/'refinement-899-public.json').write_text(json.dumps(rep,indent=2));print('899',rep,flush=True)
