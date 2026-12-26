"""Second physical night candidate using predeclared region-light diagnostics
from actual 1644 vs the fixed 50mm archival pose. Lighting estimates only,
no image projection or exact historical/current lighting claim."""
from pathlib import Path
p=Path.cwd()/'quality-pilot-387';src=(p/'render_compact_shanghai_night_city_1644.py').read_text();src=src.replace('shanghai-118f-compact-night-1644','shanghai-118f-compact-night-1645')
# Source-region ground-ray warm district anchor (-781,-821) is approximate,
# used only for low-frequency city illumination variation, not texture color.
old="th=mn(n,l,'ADD',.49,mn(n,l,'MULTIPLY',district.outputs['Fac'],.34));lit=mn(n,l,'GREATER_THAN',wn.outputs['Value'],th);st=mn(n,l,'MULTIPLY',mn(n,l,'MULTIPLY',lit,w0),mn(n,l,'ADD',.65,mn(n,l,'MULTIPLY',wn.outputs['Value'],2.0)));l.new(st,b.inputs['Emission Strength']);"
new="""wpos=n.new('ShaderNodeVectorMath');wpos.operation='DISTANCE';l.new(geo.outputs['Position'],wpos.inputs[0]);wpos.inputs[1].default_value=(-781.,821.,30.);warm=mn(n,l,'EXPONENT',mn(n,l,'MULTIPLY',wpos.outputs['Value'],-1/950.));th=mn(n,l,'SUBTRACT',.93,mn(n,l,'MULTIPLY',warm,.25));lit=mn(n,l,'GREATER_THAN',wn.outputs['Value'],th);st=mn(n,l,'MULTIPLY',mn(n,l,'MULTIPLY',lit,w0),mn(n,l,'ADD',.4,mn(n,l,'MULTIPLY',wn.outputs['Value'],.9)));st=mn(n,l,'ADD',st,mn(n,l,'ADD',.004,mn(n,l,'MULTIPLY',warm,.031)));l.new(st,b.inputs['Emission Strength']);"""
assert old in src;src=src.replace(old,new)
# Historical region statistics diagnosed overly bright homogeneous shafts,
# underlit colored globe surfaces, too bright IFC curtain-wall estimates.
src=src.replace("0:((.63,.014,.27),.85)","0:((.63,.014,.27),.52)").replace("9:((.70,.015,.33),.9)","9:((.70,.015,.33),.60)")
src=src.replace("2:((.006,.033,.30),.25),3:((.007,.041,.45),.25),4:((.004,.027,.22),.20)","2:((.006,.033,.30),.70),3:((.007,.041,.45),.72),4:((.004,.027,.22),.68)")
src=src.replace("10:((.20,.49,1.),3.0)","10:((.20,.49,1.),3.8)")
anchor="mm.append(air(m))\nV=A['V'];F0=A['F']"
repl="""if i in [2,3,4]:
  n=m.node_tree.nodes;l=m.node_tree.links;b=n.get('Principled BSDF');g=n.new('ShaderNodeNewGeometry');sep=n.new('ShaderNodeSeparateXYZ');l.new(g.outputs['Position'],sep.inputs[0]);high=mn(n,l,'GREATER_THAN',sep.outputs['Z'],170.);mx=n.new('ShaderNodeMixRGB');l.new(high,mx.inputs[0]);mx.inputs[1].default_value=(.065,.037,.16,1);mx.inputs[2].default_value=(.004,.047,.30,1);l.new(mx.outputs[0],b.inputs['Emission Color'])
 if i in [0,9]:
  b=m.node_tree.nodes.get('Principled BSDF');n=m.node_tree.nodes;l=m.node_tree.links;g=n.new('ShaderNodeNewGeometry');nt=n.new('ShaderNodeTexNoise');nt.inputs['Scale'].default_value=.027;nt.inputs['Detail'].default_value=2.;l.new(g.outputs['Position'],nt.inputs['Vector']);st=mn(n,l,'ADD',.25,mn(n,l,'MULTIPLY',nt.outputs['Fac'],.48));l.new(st,b.inputs['Emission Strength'])
 mm.append(air(m))
V=A['V'];F0=A['F']"""
assert anchor in src;src=src.replace(anchor,repl)
src=src.replace("(.16,.073,.028),.09)","(.16,.073,.028),.36)")
src=src.replace("e=np.array([.04,.18,.20])*(1.25 if i==6 else 1.)", "e=np.array([.025,.095,.13])*(1.5 if i==6 else 1.)")
src=src.replace("(w0,.47)","(w0,.25)") if '(w0,.47)' in src else src.replace("w0,.47)","w0,.25)")
src=src.replace("em.inputs[1].default_value=.66", "em.inputs[1].default_value=.52").replace("(1.,.65,.28),1.9)","(1.,.65,.28),1.15)")
src=src.replace("(.012,.016,.022),.65)","(.018,.022,.029),.65,0.,(.008,.010,.014),.30)")
src=src.replace("(.77,.012,.035),.95)","(.77,.012,.035),.53)")
# Add explicit provenance for source-region-targeted low-frequency revision.
src=src.replace("'onlyStandalonePhysicalMappedScene':True,", "'onlyStandalonePhysicalMappedScene':True,'lightingRevision':'1644 actual region diagnostics; lower window brightness/occupancy and broader faint warm district city light, reduce Pearl shaft, increase globe glazing, reduce IFC/Convention accents and approximate brighter mapped road illumination; no projected source colors or per-building exact program',")
exec(compile(src,'compact_night_refinement_1645','exec'))
