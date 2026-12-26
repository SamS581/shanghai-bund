"""Optional branch-linked dense foliage alternative, same measured and
actual scene-visibility-gated positions as 1434. Reusable linked meshes
rather than millions of unique triangles. Source colors use the same
bounded physical leaf analogue as 1434; no opacity cards, emission,
inflated terrain or altered existing canopy. Actual render required.
"""
import bpy,json,math,os,numpy as np
from pathlib import Path
p=Path.cwd()/'quality-pilot-387/route-native-canopy-1410';T=json.load(open(p/'leaf-clusters-1452/leaf-clusters-1452-public.json'));D=np.load(p/'route-corroborated-canopy-1410-private.npz');A=np.load(p/'active-leaf-occupancy-1434-private.npz');V=D['positions'];assert np.allclose(A['positions'],V);eligible=A['chosenIndices'];assert len(eligible)>=20,'Actual scene visible sparse canopy cells unavailable';sup=D['stereoSupport'];rgb=D['sourceDuskRGB'].astype('f4')/255;E=np.asarray(json.load(open(Path.cwd()/'quality-pilot-387/physical-walk-envelope-500.json'))['samples']);tiles=json.load(open('release382/Full-scene/scene-manifest.json'))['pavement']['tiles'];rng=np.random.default_rng(1453)
# Retain only actual scene visibility-qualified cells; use bounded
# route-balanced subset to control render memory. Never extend walk.
chosen=[];rows=[]
for t in tiles:
 z0,z1=t['boundsXZ'][1::2];c=eligible[(V[eligible,2]>=z0)&(V[eligible,2]<z1)]
 if len(c)>300:
  w=np.minimum(sup[c],16)*np.minimum(A['fitVisible'][c],3);c=rng.choice(c,300,replace=False,p=w/w.sum())
 left=np.interp(V[c,2],E[:,0],E[:,1]+E[:,2]);c=c[V[c,0]+.36<left];chosen.extend(c.tolist());rows.append({'tile':t['tile'],'clusterCount':len(c)})
chosen=np.asarray(chosen,'i4');assert len(chosen)>=20;Y=rgb[chosen]@np.array([.2126,.7152,.0722]);bins=np.clip(np.digitize(Y,np.quantile(Y,np.linspace(0,1,9))[1:-1]),0,7);mats=[];grow=[]
def lin(x):return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
bark=bpy.data.materials.new('1453 fine living branch physical bark');bark.use_nodes=True;bb=bark.node_tree.nodes.get('Principled BSDF');bb.inputs['Base Color'].default_value=(.055,.043,.030,1.);bb.inputs['Roughness'].default_value=.84
for k in range(8):
 sel=bins==k;obs=np.median(rgb[chosen][sel],0) if sel.any() else np.median(rgb[chosen],0);l=np.clip(lin(obs)*4.+np.array([.012,.018,.005]),.008,.20);day=np.clip(lin(np.array([.149,.173,.082]))*2.5*(.65+k*.12),.009,.20);tones=[]
 for j,f in enumerate((.75,1.,1.25)):
  m=bpy.data.materials.new(f'1453 physical leaf bin {k} tone {j}');m.use_nodes=True;n=m.node_tree.nodes;L=m.node_tree.links;b=n.get('Principled BSDF');out=n.get('Material Output');b.inputs['Base Color'].default_value=(*np.clip(l*f,0,.25),1);b.inputs['Roughness'].default_value=.76;b.inputs['Subsurface Weight'].default_value=.035;trans=n.new('ShaderNodeBsdfTranslucent');trans.inputs[0].default_value=(*np.clip(l*f*1.2,0,.32),1);mix=n.new('ShaderNodeMixShader');mix.inputs[0].default_value=.13;L.new(b.outputs[0],mix.inputs[1]);L.new(trans.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],out.inputs['Surface']);tones.append(m);grow.append((b,trans,l*f,day*f))
 mats.append(tones)
# Four shape variants per density and color bin, shared mesh data
# reused across scene objects. Blender XYZ axes map from local source
# coordinates with vertical Z. Template local axis rotation arbitrary.
meshmap={};meta={}
for q in T['rows']:
 if q['style'] not in ('medium','dense'):continue
 a=np.load(p/'leaf-clusters-1452'/q['file']);V0=a['V'];F=a['F'];M=a['M']
 for k in range(8):
  key=(q['style'],q['variant'],k);m=bpy.data.meshes.new(f'1453 shared {q["style"]} {q["variant"]} color {k}');m.vertices.add(len(V0));m.vertices.foreach_set('co',V0.ravel());m.loops.add(F.size);m.loops.foreach_set('vertex_index',F.ravel());m.polygons.add(len(F));m.polygons.foreach_set('loop_start',np.arange(len(F),dtype='i4')*3);m.polygons.foreach_set('loop_total',np.full(len(F),3,'i4'));m.update(calc_edges=True);m.validate(verbose=False)
  for mm in mats[k]+[bark]:m.materials.append(mm)
  m.polygons.foreach_set('material_index',M.astype('i4'));m.polygons.foreach_set('use_smooth',np.ones(len(F),'?'));m.update();meshmap[key]=m;meta[key]=q
co=bpy.data.collections.new('1453 optional measured branch-linked canopy');bpy.context.scene.collection.children.link(co);objects=[];leafCount=0;effectiveTriangles=0;meshNames=set();placements=[]
for i,bi in zip(chosen,bins):
 # Medium in weaker cells, dense with stronger support. The source
 # optical coverage diagnostic supports higher coverage than sparse
 # clusters but is not a literal k-to-leaf count conversion.
 density='dense' if sup[i]>=10 and A['fitVisible'][i]>=2 else 'medium';key=(density,int(rng.integers(4)),int(bi));m=meshmap[key];q=meta[key];ob=bpy.data.objects.new('1453 measured source branch cluster '+str(i),m);co.objects.link(ob);x,y,z=V[i];ob.location=(float(x),float(-z),float(y));ob.rotation_euler=(float(rng.uniform(-.25,.25)),float(rng.uniform(-.25,.25)),float(rng.uniform(0,2*np.pi)));sc=float(rng.uniform(.84,1.08));ob.scale=(sc,)*3;ob.hide_render=True;objects.append(ob);leafCount+=q['leafCount'];effectiveTriangles+=q['triangles'];meshNames.add(m.name);placements.append({'voxelIndex':int(i),'style':density,'variant':key[1],'scale':sc})
prev=bpy.app.driver_namespace['apply_selected_923']
def mode(m):
 prev(m);enabled=os.getenv('BUND_ROUTE_CANOPY','0')=='1' and m in os.getenv('BUND_ROUTE_CANOPY_MODES','day,dusk,night').split(',')
 for ob in objects:ob.hide_render=not enabled
 for b,tr,l,day in grow:
  c=day if m=='day' else l;b.inputs['Base Color'].default_value=(*np.clip(c,0,.25),1);tr.inputs[0].default_value=(*np.clip(c*1.2,0,.32),1)
bpy.app.driver_namespace['apply_selected_923']=mode
rep={'actualSourceVisibleCandidateCells':int(len(eligible)),'linkedMeshObjectCount':len(objects),'sharedMeshCountUsed':len(meshNames),'uniqueMeshTrianglesUsed':sum(len(bpy.data.meshes[n].polygons)for n in meshNames),'instancedEffectiveTriangles':effectiveTriangles,'instancedLeafCount':leafCount,'mediumClusters':sum(q['style']=='medium' for q in placements),'denseClusters':sum(q['style']=='dense'for q in placements),'rows':rows,'limits':'Optional actual scene branch-linked non-billboard leaf cluster candidate in measured visibility-gated cells; conservative navigation margin and exact shared meshes. Source radiance palette bounded analogue, no exact botanical reconstruction. Actual matched and translated render tests required.'};(p/'leaf-clusters-1452/scene-1453-public.json').write_text(json.dumps(rep,indent=2));(p/'leaf-clusters-1452/placements-1453-private.json').write_text(json.dumps(placements));print('1453 route cluster candidate',rep,flush=True)
