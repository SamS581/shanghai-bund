"""Actual bounded source65 preview with five independently located trees,
four located seat groups, and reuse of compatible prior source support.
No change to local grade, source XZ locations, upper route or ferry access.
Same temporary camera-local frustum pruning, not a direct photometric test."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_signal_paving_bands_1640.py').read_text();src=src.replace('signal-plaza-paving-bands-actual-1640','signal-seating-groups-actual-1649').replace("s.cycles.texture_limit_render='512'","s.cycles.texture_limit_render='1024'")
anchor='# Check original bounding corners against every expanded view plane.'
new="""# Load separate multi-view-located seating groups; no cloning or ground edits.
D9=J/'signal-seating-groups-candidate';D10=J/'signal-paving-preserved-atlas-1646';newtree,nt2=load_fixture(D9,'five-young-tree-groups-geometry-v1','1649 five distinct source-constrained tree groups');newbench,nb2=load_fixture(D9,'four-located-seating-groups-geometry-v1','1649 four distinct located L seating groups');
for m in newtree.data.materials:m.use_backface_culling=False
# Preserve every existing new source texel plus previous qualified atlas
# only in original geometry agreement. No texture pixels committed publicly.
merged=bpy.data.images.load(str(D10/'plaza-observed-reused-old-private.png'),check_existing=True);replaced=0
for mat in bpy.data.materials:
 if mat.name.startswith('1637 ')and mat.use_nodes:
  for node in mat.node_tree.nodes:
   if node.type=='TEX_IMAGE' and node.image and node.image.name.startswith('plaza-observed-dusk-private'):
    node.image=merged;replaced+=1
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();sourcegroups=json.load(open(D9/'five-young-tree-groups-geometry-v1-public.json'))['groups'];rays=[]
for name,q0 in sourcegroups.items():
 pos=np.array(q0['renderGroundRootXYZ']);pr=pos+np.array([.55,0.,.0]);hit,pt,n,i,ob,_=s.ray_cast(dg,world(pr+[0.,.45,0.]),Vector((0,0,-1)),distance=.85);rays.append({'tree':name,'renderFloorReferenceY':float(pos[1]),'actualNeighborFirstHit':ob.name if hit else None,'heightErrorM':float(pt.z-pos[1])if hit else None,'sourceRootHeightDeviationM':q0['sourceRootToRenderedGradeDeltaM']})
r['additionalSeatingGroups']={'treeTriangles':nt2,'benchTriangles':nb2,'nearPitActualFloorRays':rays,'sourceAtlasReplacedMaterials':replaced,'textureReuseEvidence':json.load(open(D10/'preserved-source-texture-public.json')),'limits':'Prior and new source geometry not moved; selected modeled grade differs from source root for D/E/F. No surveyed positions/grade, access or final selection. Actual physical canopy/benches authored.'};print('1649 added',nt2,nb2,replaced,rays,flush=True)
""";assert anchor in src;src=src.replace(anchor,new+anchor)
exec(compile(src,'seating-groups-actual-1649','exec'))
