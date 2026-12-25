"""Reconstruct the white historic frontage (mapped building 178405874)
from nine measured opening axes, actual roof and entry bounds and native
training radiance. Existing deep mapped building retained behind the front.
Day/night unobserved appearance is explicitly physically inferred."""
import bpy,json,numpy as np
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';d=p/'white-facade-front-707';m=json.load(open(d/'window-axes-708-private.json'));r=json.load(open(d/'outline-709-private.json'));t=json.load(open(d/'front-native-710-private.json'))
C=np.array(m['centerXZ']);a=np.deg2rad(m['orientationEastDeg']);E=np.array([np.cos(a),np.sin(a)]);N=np.array([np.sin(a),-np.cos(a)]);cb=Vector((C[0],-C[1],0));eb=Vector((E[0],-E[1],0));nb=Vector((N[0],-N[1],0));n0,n1=r['alongRangeM'];base=-3.4;top=float(np.mean(r['copingHeightsM']));front=.10;back=-4.65
def W(e,n,y):return tuple(cb+eb*e+nb*n+Vector((0,0,y)))
def mt(name,col,rough=.72,actual=False,night=.04):
 ma=bpy.data.materials.new('714 '+name);ma.use_nodes=True;n=ma.node_tree.nodes;l=ma.node_tree.links;bs=n.get('Principled BSDF');out=n.get('Material Output');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Roughness'].default_value=rough
 geo=n.new('ShaderNodeNewGeometry');noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=48;noise.inputs['Detail'].default_value=3;l.new(geo.outputs['Position'],noise.inputs[0]);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.12;bump.inputs['Distance'].default_value=.012;l.new(noise.outputs['Fac'],bump.inputs['Height']);l.new(bump.outputs[0],bs.inputs['Normal'])
 v=n.new('ShaderNodeValue');v.name='714 inferred night';v['nightWeight']=night;v.outputs[0].default_value=0.;bs.inputs['Emission Color'].default_value=(.48,.29,.085,1);l.new(v.outputs[0],bs.inputs['Emission Strength'])
 if actual:
  def f(op,a,b):
   q=n.new('ShaderNodeMath');q.operation=op
   for i,x in enumerate((a,b)):
    if isinstance(x,(float,int)):q.inputs[i].default_value=x
    else:l.new(x,q.inputs[i])
   return q.outputs[0]
  sub=n.new('ShaderNodeVectorMath');sub.operation='SUBTRACT';l.new(geo.outputs['Position'],sub.inputs[0]);sub.inputs[1].default_value=cb;dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';l.new(sub.outputs[0],dot.inputs[0]);dot.inputs[1].default_value=nb;sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);uv=n.new('ShaderNodeCombineXYZ');u0,u1=t['alongRangeM'];v0,v1=t['heightRangeM'];l.new(f('DIVIDE',f('SUBTRACT',dot.outputs['Value'],u0),u1-u0),uv.inputs[0]);l.new(f('DIVIDE',f('SUBTRACT',sep.outputs['Z'],v0),v1-v0),uv.inputs[1]);im=n.new('ShaderNodeTexImage');im.image=bpy.data.images.load(str(d/'front-native-710-rgba.png'),check_existing=True);im.image.pack();im.extension='CLIP';l.new(uv.outputs[0],im.inputs[0]);em=n.new('ShaderNodeEmission');l.new(im.outputs['Color'],em.inputs[0]);sw=n.new('ShaderNodeValue');sw.name='714 observed dusk';sw.outputs[0].default_value=0.;q=n.new('ShaderNodeMixShader');l.new(f('MULTIPLY',sw.outputs[0],im.outputs['Alpha']),q.inputs[0]);l.new(bs.outputs[0],q.inputs[1]);l.new(em.outputs[0],q.inputs[2]);l.new(q.outputs[0],out.inputs['Surface'])
 return ma
stone=mt('front limestone',(.40,.37,.34),actual=True);glass=mt('front dark glazing',(.025,.032,.038),.31,True,.22);lobby=mt('tall lobby glazing',(.14,.115,.072),.32,True,1.0);trim=mt('front limestone pilaster',(.42,.39,.355),actual=True);side=mt('inferred solid side',(.36,.34,.32));roof=mt('roof and recess',(.17,.16,.15),night=.02);metal=mt('dark metal framing',(.027,.031,.034),.35,night=.06)
P={};F={}
def poly(label,ma,verts):
 k=(label,ma.name);v=P.setdefault(k,[]);f=F.setdefault(k,[]);i=len(v);v.extend(verts);f.append(tuple(range(i,i+len(verts))))
def wall(label,ma,a,b,lo,hi,E=front):
 if b>a+1e-4 and hi>lo+1e-4:poly(label,ma,[W(E,a,lo),W(E,b,lo),W(E,b,hi),W(E,a,hi)])
def box(label,ma,e0,e1,a,b,lo,hi):
 v=[W(e,n,y) for y in (lo,hi) for e,n in ((e0,a),(e1,a),(e1,b),(e0,b))]
 for f in [(0,3,2,1),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]:poly(label,ma,[v[j] for j in f])
# All nine upper rows; actual source has a blank central middle section and
# a large glazed entry. Lower repeated levels inferred from source cues.
wins=[];axes=m['windowAxesAlongM']
for i,n in enumerate(axes):
 wins.append((n-.66,n+.66,m['upperWindowCenterY']-.60,m['upperWindowCenterY']+.60,glass,2))
 wins.append((n-.70,n+.70,m['lowerWindowCenterY']-1.48,m['lowerWindowCenterY']+1.48,glass,2))
 if i<3 or i>5:
  for y,h in [(7.05,1.47),(2.85,1.55),(-1.15,1.57)]:wins.append((n-.70,n+.70,y-h,y+h,lobby if y<4 else glass,2))
entry=r['largeGlazedEntryAlongAndHeightM'];wins.append((entry[0],entry[1],max(base,entry[2]),entry[3],lobby,4))
# Front below edge parapet. Actual upper roof balustrade has visible open
# slots; physically modeled, never a sky texture glued to the front.
wallTop=top-.82;us=sorted(set([n0,n1]+[v for w in wins for v in w[:2]]));ys=sorted(set([base,wallTop]+[v for w in wins for v in w[2:4] if base<v<wallTop]))
for a,b in zip(us[:-1],us[1:]):
 for lo,hi in zip(ys[:-1],ys[1:]):
  if any(w[0]<(a+b)/2<w[1] and w[2]<(lo+hi)/2<w[3] for w in wins):continue
  wall('actual front masonry',stone,a,b,lo,hi)
for i,(a,b,lo,hi,ma,div) in enumerate(wins):
 e=front-(.8 if i==len(wins)-1 else .36)
 wall('physical inset glazing',ma,a,b,lo,hi,e)
 for x in (a,b):poly('stone jamb return',stone,[W(front,x,lo),W(front,x,hi),W(e,x,hi),W(e,x,lo)])
 for y in (lo,hi):poly('stone sill and header',stone,[W(front,a,y),W(front,b,y),W(e,b,y),W(e,a,y)])
 for x in np.linspace(a,b,div+1)[1:-1]:wall('vertical mullion',metal,x-.028,x+.028,lo,hi,e+.04)
 if hi-lo>2:wall('horizontal transom',metal,a,b,lo+(hi-lo)*.42-.032,lo+(hi-lo)*.42+.032,e+.04)
# Side, closure and tapered top of adjacent mapped structure. Old generic
# mapped body is 3.3m behind actual plane, retain its actual larger footprint.
for n in (n0,n1):poly('physical solid flanking wall',side,[W(front,n,base),W(front,n,wallTop),W(back,n,wallTop),W(back,n,base)])
poly('solid roof deck',roof,[W(front,n0,wallTop),W(back,n0,wallTop),W(back,n1,wallTop),W(front,n1,wallTop)])
box('roof short backing',roof,back,-1.7,n0,n1,wallTop,top-.25)
box('actual top coping',trim,-.10,.23,n0,n1,top-.16,top)
box('roof lower horizontal sill',trim,-.06,.2,n0,n1,wallTop,wallTop+.16)
for n in np.linspace(n0+.13,n1-.13,10):box('balustrade upright',trim,-.04,.18,n-.12,n+.12,wallTop,top)
# Thin window lintels and actual pilaster edges, not obstructing openings.
for x in (n0+.18,n1-.18):box('vertical corner edge',trim,front,front+.13,x-.12,x+.12,base,wallTop)
for x in np.linspace(entry[0]+.3,entry[1]-.3,5):box('large lobby vertical frame',metal,front-.69,front-.62,x-.025,x+.025,max(base,entry[2]),entry[3]-.1)
for (label,mn),v in P.items():
 me=bpy.data.meshes.new('714 '+label);me.from_pydata(v,[],F[(label,mn)]);me.update();o=bpy.data.objects.new('landmark 178405874 part 714 '+label,me);bpy.context.collection.objects.link(o);me.materials.append(bpy.data.materials[mn]);o.pass_index=7141
rep={'buildingId':'178405874','measuredWidthM':float(n1-n0),'roofCopingHeightM':top,'measuredWindowAxes':len(axes),'physicalOpenings':len(wins),'glazedEntryWidthM':entry[1]-entry[0],'glazedEntryHeightM':entry[3]-max(base,entry[2]),'faces':sum(map(len,F.values())),'mappedRearRetained':True,'limits':'Measured top window axes, actual roof/door outline on plane; inferred depths and lower rows. Actual dusk texture, physically inferred unobserved day/night. Test on independent whole photograph.'};(d/'scene-714-public.json').write_text(json.dumps(rep,indent=2));print('714',rep,flush=True)
