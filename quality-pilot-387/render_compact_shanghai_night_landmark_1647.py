"""Third physical night candidate: mapped Wanxiang Plaza, source-supported
vertical stone grid, approximate historical lighting, and inferred road
light points over mapped road centerlines. No photogrammetric image overlay,
no exact light or real street-lamp survey."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';outer=(p/'render_compact_shanghai_night_refine_1645.py').read_text();exec(compile(outer.split("exec(compile(src,'compact_night_refinement_1645','exec'))")[0],'brightness-v2-part','exec'));src=src.replace('shanghai-118f-compact-night-1645','shanghai-118f-compact-night-1647')
anchor="R=np.array(list(rmasks.values())).any(0);good=~R;"
new="""WQ=json.load(open(J/'wanxiang-vertical-grid-1644/wanxiang-public.json'));rmasks['Wanxiang exact mapped whole footprint']=inside_pad(P,WQ['mappedWholeXZ'],1.1)
R=np.array(list(rmasks.values())).any(0);good=~R;""";assert anchor in src;src=src.replace(anchor,new)
anchor2="# Actual fixed 50mm archived camera fitted independently"
inject="""# Wanxiang Plaza white natural stone grid from architect primary evidence,
# effective 84m photo-height upper bound, nominal architect approx80m.
WA=np.load(J/'wanxiang-vertical-grid-1644/wanxiang-mesh.npz');wm=[]
for q in WQ['materials']:
 m=basic('Wanxiang '+q['name'],q['baseColorLinear'],q['roughness'],q['metallic'],q['nightEmissionColorLinear'],q['nightEmissionStrength']);wm.append(air(m))
wan=mesh('1647 actual source-informed mapped Wanxiang Plaza',WA['vertices'],WA['triangles'],WA['material_ids'],wm,True)
# Inferred small warm lamp heads and low-level pools only on actual mapped
# road-centerline corridors. Historical appearance cue, not surveyed fixtures.
RL=np.load(J/'night-mapped-road-lights-1647/mapped-road-lights-candidate.npz');rm0=air(basic('inferred warm road lamp heads',(.55,.35,.14),.42,.1,(1.,.58,.13),3.4));rm1=air(basic('inferred soft mapped road illumination',(.04,.025,.014),.92,0.,(.22,.10,.025),.08));roads=mesh('1647 inferred mapped road aggregate illumination',RL['V'],RL['F'],RL['M'],[rm0,rm1],True)
""";assert anchor2 in src;src=src.replace(anchor2,inject+anchor2)
# Rebalance convention dome varied glazing and brighten physical grid lines.
src=src.replace("e=np.array([.025,.095,.13])*(1.5 if i==6 else 1.)", "e=np.array({4:[.026,.155,.20],5:[.007,.038,.06],6:[.045,.25,.30],7:[.074,.16,.13]}[i])").replace("elif i==12:st=.76","elif i==12:st=1.35")
# Subtle actual scene optical glow from geometry (not photo overlay).
u="rep={'onlyStandalonePhysicalMappedScene':True,";r="""s.use_nodes=True;cn=s.node_tree.nodes;cl=s.node_tree.links;cn.clear();r0=cn.new('CompositorNodeRLayers');gg=cn.new('CompositorNodeGlare');gg.glare_type='FOG_GLOW';gg.quality='HIGH';gg.threshold=1.2;gg.size=7;gg.mix=-.88;co=cn.new('CompositorNodeComposite');cl.new(r0.outputs['Image'],gg.inputs['Image']);cl.new(gg.outputs['Image'],co.inputs['Image'])
rep={'onlyStandalonePhysicalMappedScene':True,'additionalWanxiangTriangles':len(wan.data.polygons),'inferredMappedRoadLightTriangles':len(roads.data.polygons),'subtleOpticalGlowFromEmissiveGeometry':True,""";assert u in src;src=src.replace(u,r)
exec(compile(src,'compact_night_mapped_landmark_1647','exec'))
