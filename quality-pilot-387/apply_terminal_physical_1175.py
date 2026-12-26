"""Optional architect/source-informed curved glazed terminal fronts and white
mullion illumination, fixed on multi-photo-supported mapped face candidates.
Physical curved surfaces, no source billboard. Dimensions, exact cladding
and light state inferred; no claim of precise architectural reconstruction."""
import bpy,numpy as np,math,json,os
from mathutils import Vector
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';d=p/'north-night-context-1158';S=json.load(open(d/'terminal-1173-surface-private.json'));G=json.load(open(p/'north-context-1016/actual-north-context-1029-private.json'));R=json.load(open(d/'terminal-1174-grid-public.json'));created=[];power=[];rows=[];modes=set(os.getenv('BUND_TERMINAL_MODES','night,day,dusk').split(','))
def B(x):return (float(x[0]),float(-x[2]),float(x[1]))
def lin(a):
 a=np.array(a);return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
glass=np.clip(lin(R['darkGlassMedianRGB'])*.75,.012,.2);white=lin(R['gridMedianRGB'])
for q in S['faces']:
 i=q['objectId'];P=np.array(q['cornersWorld']);L=q['widthM'];H=q['heightM'];floor=float(P[:,1].min());top=float(P[:,1].max());assert len(P)==4
 F=P[np.argsort(P[:,1])[:2]].copy();A,C=F;T=C-A;T[1]=0;T/=np.linalg.norm(T);N=np.array([T[2],0,-T[0]]);cent=np.array(G[i]['V']).mean(0)
 if np.dot(N,(A+C)/2-cent)<0:N=-N
 # Existing face base remains, curved exterior screen projects slightly
 # outside the mapped solid. Continuous from floor to top; 1.6m bow limit.
 # Bottom 12% of photo screens occupied by trees/foreground, so trim to
 # actual-like raised main glazed band. Shape is an explicitly inferred skin.
 low=floor+.18*H;high=top-.08*H;h=high-low;nx=max(7,int(math.ceil(L/1.5)));ny=max(10,int(math.ceil(h/1.3)))
 V=[];faces=[];coords=[]
 for j,r in enumerate(np.linspace(0,1,ny+1)):
  bow=.12+R['estimatedBowDepthM']*(.15+.85*(2*r-1)**2)
  for k,u in enumerate(np.linspace(0,1,nx+1)):
   a=A+(C-A)*u+N*bow;a[1]=low+r*h;V.append(a)
 for j in range(ny):
  for k in range(nx):
   at=j*(nx+1)+k;faces.append((at,at+1,at+nx+2,at+nx+1));coords.append([(L*k/nx,h*j/ny),(L*(k+1)/nx,h*j/ny),(L*(k+1)/nx,h*(j+1)/ny),(L*k/nx,h*(j+1)/ny)])
 name=f'1175 curved terminal glazing {i}:{q["face"]}';me=bpy.data.meshes.new(name);me.from_pydata([B(v) for v in V],[],faces);me.update();ob=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(ob);created.append(ob);uv=me.uv_layers.new(name='1175 metric facade')
 for f,a in zip(me.polygons,coords):
  f.use_smooth=True
  for li,uv0 in zip(f.loop_indices,a):uv.data[li].uv=uv0
 mat=bpy.data.materials.new(name);mat.use_nodes=True;me.materials.append(mat);n=mat.node_tree.nodes;l=mat.node_tree.links;b=n.get('Principled BSDF');b.inputs['Metallic'].default_value=.30;b.inputs['IOR'].default_value=1.48;b.inputs['Roughness'].default_value=.28
 def op(k,a,c=0.):
  t=n.new('ShaderNodeMath');t.operation=k
  for j,x in enumerate((a,c)):
   if isinstance(x,(int,float,np.floating)):t.inputs[j].default_value=float(x)
   else:l.new(x,t.inputs[j])
  return t.outputs[0]
 def mix(a,c,f):
  t=n.new('ShaderNodeMixRGB');l.new(f,t.inputs[0])
  for j,v in enumerate((a,c),1):
   if isinstance(v,(tuple,list,np.ndarray)):t.inputs[j].default_value=(*v,1)
   else:l.new(v,t.inputs[j])
  return t.outputs[0]
 t=n.new('ShaderNodeUVMap');t.uv_map=uv.name;sep=n.new('ShaderNodeSeparateXYZ');l.new(t.outputs[0],sep.inputs[0]);X=sep.outputs['X'];Y=sep.outputs['Y']
 # Whole coherent lines, not sparse per-pixel lights; inferred visible
 # architectural grids with modest variable white/blue state.
 nxg=max(3,round(L/R['nominalHorizontalPitchM']));nyg=max(6,round(h/R['nominalGridVerticalPitchM']));u=op('FRACT',op('MULTIPLY',X,nxg/L));v=op('FRACT',op('MULTIPLY',Y,nyg/h));um=op('MAXIMUM',op('LESS_THAN',u,.055),op('GREATER_THAN',u,.945));vm=op('MAXIMUM',op('LESS_THAN',v,.055),op('GREATER_THAN',v,.945));grid=op('MAXIMUM',um,vm)
 color=mix(glass,(.55,.60,.64),grid);l.new(color,b.inputs['Base Color']);rough=op('ADD',.25,op('MULTIPLY',grid,.19));l.new(rough,b.inputs['Roughness']);bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.38;bump.inputs['Distance'].default_value=.09;l.new(grid,bump.inputs['Height']);l.new(bump.outputs[0],b.inputs['Normal'])
 powerGate=n.new('ShaderNodeValue');powerGate.outputs[0].default_value=0.;power.append(powerGate);l.new(op('MULTIPLY',grid,powerGate.outputs[0]),b.inputs['Emission Strength']);b.inputs['Emission Color'].default_value=(*white,1)
 rows.append({'objectId':i,'sourceFace':q['face'],'physicalCurvedQuads':len(faces),'gridBays':nxg,'gridRows':nyg,'supportViews':q['supportViews']})
assert len(created)>=4
# Source 192 has min_level=7 of 8; it is an upper connecting structure,
# not a full solid to grade. Make reversible physical lower-volume correction.
connect=bpy.data.objects[G[192]['object']];connect.data=connect.data.copy();old=np.array([v.co[:] for v in connect.data.vertices],dtype='f4');candidate=old.copy();MW=connect.matrix_world;inv=MW.inverted();world=np.array([MW@v.co for v in connect.data.vertices]);yTop=world[:,2].max()
for j,v in enumerate(world):
 if v[2]<yTop-3.4:
  v[2]=yTop-3.4;candidate[j]=inv@Vector(v)
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);on=mode in modes
 for o in created:o.hide_render=not on;o.hide_viewport=not on
 for x in power:x.outputs[0].default_value=1.45 if on and mode=='night' else .34 if on and mode=='dusk' else 0.
 connect.data.vertices.foreach_set('co',(candidate if on else old).ravel());connect.data.update()
bpy.app.driver_namespace['apply_selected_923']=mode
(d/'terminal-1175-scene-public.json').write_text(json.dumps({'modes':sorted(modes),'faces':rows,'connectorMinLevel7Of8Correction':True,'limits':'Five repeatedly supported mapped face candidates, actual photo grid palette, architect describes flowing glass skin. Curvature, bay pitch, prominent lighting and connector clearance estimated. No claim of exact recent lighting or survey, validate actual translated and independent photos.'},indent=2));print('1175 curved terminal candidates',rows,flush=True)
