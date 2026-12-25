"""Actual physical scene candidate for omitted Huangpu Park memorial, with
frozen independent-tested 1078 tapered pylons. Mapped circular terrace
and unseen connecting braces are estimated. Day/dusk/night same geometry.
No third-party photographs embedded, no walkable area added."""
import bpy,math,numpy as np,json
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387/north-context-1016/memorial-1078';r=json.load(open(p/'geometry-1078-private.json'));fit=r['parameters'];F=r['faces'];C=np.array([fit['centerX'],fit['centerZ']]);objs=[]
mat=bpy.data.materials.new('1080 memorial physically shaded pale stone');mat.use_nodes=True;n=mat.node_tree.nodes;l=mat.node_tree.links;bs=n.get('Principled BSDF');bs.inputs['Roughness'].default_value=.8;bs.inputs['Metallic'].default_value=0
geo=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(geo.outputs['Position'],sep.inputs[0]);dot=n.new('ShaderNodeVectorMath');dot.operation='DOT_PRODUCT';dot.inputs[1].default_value=(.78,.63,0);l.new(geo.outputs['Position'],dot.inputs[0]);combine=n.new('ShaderNodeCombineXYZ');l.new(dot.outputs['Value'],combine.inputs['X']);l.new(sep.outputs['Z'],combine.inputs['Y']);brick=n.new('ShaderNodeTexBrick');l.new(combine.outputs[0],brick.inputs['Vector']);brick.inputs['Scale'].default_value=1;brick.inputs['Brick Width'].default_value=1.1;brick.inputs['Row Height'].default_value=.46;brick.inputs['Mortar Size'].default_value=.006;brick.inputs['Mortar Smooth'].default_value=.006;brick.inputs['Color1'].default_value=(.46,.41,.35,1);brick.inputs['Color2'].default_value=(.41,.37,.32,1);brick.inputs['Mortar'].default_value=(.25,.22,.19,1);l.new(brick.outputs['Color'],bs.inputs['Base Color']);b=n.new('ShaderNodeBump');b.inputs['Strength'].default_value=.16;b.inputs['Distance'].default_value=.012;l.new(brick.outputs['Fac'],b.inputs['Height']);l.new(b.outputs[0],bs.inputs['Normal'])
# Distant low-energy dusk lighting of actual pale surface; avoid a baked light
# billboard. Night lighting estimated independently, not 2021 event colors.
strength=n.new('ShaderNodeValue');strength.name='1080 pale stone ambient lift';strength.outputs[0].default_value=.17;l.new(strength.outputs[0],bs.inputs['Emission Strength']);l.new(brick.outputs['Color'],bs.inputs['Emission Color'])
def obj(name,V,F):
 me=bpy.data.meshes.new(name);me.from_pydata((np.asarray(V)[:,[0,2,1]]*[1,-1,1]).tolist(),[],F);me.update();o=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(o);me.materials.append(mat);objs.append(o);return o
for i,v in enumerate(r['pylonVertices']):obj('1080 source fitted memorial pylon '+str(i),v,F)
# The public mapped 42m envelope is a monument/terrace boundary, not a
# measured wall profile. Three progressively inset, low stepped platforms.
P=np.asarray(r['mapFootprintXZ'])[:-1];center=P.mean(0)
for i,(scale,y0,y1) in enumerate([(1.,-3.4,-.3),(.96,-.3,.65),(.92,.65,fit['baseY'])]):
 Q=center+(P-center)*scale;N=len(Q);V=np.concatenate([np.column_stack([Q[:,0],np.full(N,y0),Q[:,1]]),np.column_stack([Q[:,0],np.full(N,y1),Q[:,1]])]);faces=[tuple(range(N,2*N))]+[(j,(j+1)%N,(j+1)%N+N,j+N) for j in range(N)];obj('1080 inferred memorial circular terrace '+str(i),V,faces)
# Inner braces per documented architectural morphology; deliberately simple.
# They occupy only space between the three pylons and do not widen envelope.
for idx,y in enumerate([fit['baseY']+13.,fit['baseY']+27.,fit['baseY']+39.]):
 t=(y-fit['baseY'])/(fit['topY']-fit['baseY']);rad=(1-t)*fit['bottomRadiusM']+t*fit['topRadiusM'];R=max(.6,rad-1.0);ang=np.deg2rad(fit['yawDegrees']+np.arange(3)*120);Q=C+R*np.column_stack([np.cos(ang),np.sin(ang)]);V=np.concatenate([np.column_stack([Q[:,0],np.full(3,y),Q[:,1]]),np.column_stack([Q[:,0],np.full(3,y+.8),Q[:,1]])]);obj('1080 inferred internal brace '+str(idx),V,[(0,2,1),(3,4,5),(0,1,4,3),(1,2,5,4),(2,0,3,5)])
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(mode):
 prev(mode);strength.outputs[0].default_value={'day':0.,'dusk':.14,'night':.23}.get(mode,.1)
bpy.app.driver_namespace['apply_selected_923']=mode
(p/'scene-1080-public.json').write_text(json.dumps({'objects':len(objs),'pylons':3,'mapTerraces':3,'estimatedInnerBraces':3,'sharedGeometryModes':['day','dusk','night'],'limits':'Approximate solid stone geometry, hand-read native source fit, procedural material; visible structure candidate only, no new navigation.'},indent=2));print('1080 memorial geometry',len(objs),flush=True)
# Read-only exact active-source audit; isolated globals prevent mode changes.
exec(compile((Path.cwd()/'quality-pilot-387/export_active_north_projector_1090.py').read_text(),'active_source_audit','exec'),{'__name__':'__main__'})
