"""Reference-informed candidate physical city atmospheric perspective.
Render same geometry through the single-skin gallery. Source only used
to estimate attenuation and airlight, no photo pixels built into scene."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_host_taper_1613.py').read_text()
exec(compile(src.split('# Follow through candidate')[0].replace("actual-1613","actual-1617"),'taper_base','exec'))
fit=json.load(open(D/'atmosphere-reference-1614/atmospheric-evidence-public.json'));beta=fit['boundedTestBetaPerM'];air=fit['airlightLinearRGB']
# Distance-dependent airlight is attached to actual exterior surfaces.
# Use physically meaningful transmittance exp(-beta*d), gated to direct
# camera/transmitted rays. Sky uses same airlight for direct/transmission;
# old sky remains lighting source for an isolated atmospheric comparison.
grp=bpy.data.node_groups.new('1615 atmospheric camera-ray mixture','ShaderNodeTree')
grp.interface.new_socket(name='Existing Surface',in_out='INPUT',socket_type='NodeSocketShader')
grp.interface.new_socket(name='Camera Position',in_out='INPUT',socket_type='NodeSocketVector')
grp.interface.new_socket(name='Atmosphere Surface',in_out='OUTPUT',socket_type='NodeSocketShader')
n=grp.nodes;l=grp.links
inp=n.new('NodeGroupInput');out=n.new('NodeGroupOutput')
geo=n.new('ShaderNodeNewGeometry');dst=n.new('ShaderNodeVectorMath');dst.operation='DISTANCE';l.new(geo.outputs['Position'],dst.inputs[0]);l.new(inp.outputs['Camera Position'],dst.inputs[1])
D1=mathnode(n,l,'MAXIMUM',mathnode(n,l,'SUBTRACT',dst.outputs['Value'],25.),0.)
fac=mathnode(n,l,'SUBTRACT',1.,mathnode(n,l,'EXPONENT',mathnode(n,l,'MULTIPLY',D1,-beta)))
lp=n.new('ShaderNodeLightPath');gate=mathnode(n,l,'MAXIMUM',lp.outputs['Is Camera Ray'],lp.outputs['Is Transmission Ray'])
fac=mathnode(n,l,'MULTIPLY',fac,gate);em=n.new('ShaderNodeEmission');em.inputs[0].default_value=(*air,1);em.inputs[1].default_value=1.;mx=n.new('ShaderNodeMixShader');l.new(fac,mx.inputs[0]);l.new(inp.outputs['Existing Surface'],mx.inputs[1]);l.new(em.outputs[0],mx.inputs[2]);l.new(mx.outputs[0],out.inputs['Atmosphere Surface'])
materials={}
for o in list(bpy.data.objects):
 if o.type!='MESH' or o.hide_render or o.name.startswith(('1609 actual 118F','1609 transparent rendered north')):continue
 for m in o.data.materials:
  if m and m.use_nodes and m.name not in materials:materials[m.name]=m
instances=[];mod=[]
for m in materials.values():
 N=m.node_tree.nodes;L=m.node_tree.links;outs=[x for x in N if x.type=='OUTPUT_MATERIAL' and x.is_active_output and x.inputs['Surface'].is_linked]
 if not outs:continue
 out0=outs[0];old=out0.inputs['Surface'].links[0].from_socket;node=N.new('ShaderNodeGroup');node.node_tree=grp;L.new(old,node.inputs['Existing Surface']);L.new(node.outputs['Atmosphere Surface'],out0.inputs['Surface']);m.cycles.emission_sampling='NONE';instances.append(node);mod.append(m.name)
# preserve exterior diffuse lighting, change only directly viewed sky.
N=s.world.node_tree.nodes;L=s.world.node_tree.links;bg0=N.get('Background');out0=N.get('World Output');bg1=N.new('ShaderNodeBackground');bg1.inputs[0].default_value=(*air,1);bg1.inputs[1].default_value=1.;lp=N.new('ShaderNodeLightPath');gt=mathnode(N,L,'MAXIMUM',lp.outputs['Is Camera Ray'],lp.outputs['Is Transmission Ray']);mx=N.new('ShaderNodeMixShader');L.new(gt,mx.inputs[0]);L.new(bg0.outputs[0],mx.inputs[1]);L.new(bg1.outputs[0],mx.inputs[2]);L.new(mx.outputs[0],out0.inputs['Surface'])
rep={'referenceBetaPerM':beta,'airlightLinearRGB':air,'exteriorMaterialCount':len(mod),'excludesInterior':True,'surfaceEmissionSampling':'NONE (non-lighting atmospheric shader)','distanceOffsetM':25.,'atmosphereTransmittanceAtM':{str(d0):float(np.exp(-beta*max(0,d0-25))) for d0 in [500,1000,2000,4000,6000,10000,12000]},'limits':'Source-informed approximate direct-view atmosphere using distance to actual 3D surfaces. Not measured weather or multiple-scattering physical radiative transfer; sky lighting unchanged for controlled appearance test. No source photo pixels embedded.'}
(O/'atmosphere-render-1615-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['north-near','northwest-wide'];s.cycles.samples=16;s.cycles.use_denoising=False;rows=[]
for key in keys:
 ca=q['cameras'][key];C1=np.array(ca['cameraWorldM']);fw=np.array(ca['forwardWorld']);cam=s.camera;cam.location=world(C1);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=36/(2*math.tan(math.radians(ca['horizontalFovDeg'])/2));cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=20000
 for node in instances:node.inputs['Camera Position'].default_value=cam.location
 s.render.filepath=str(O/(key+'.png'));t0=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':C1.tolist(),'actualRender':True,'seconds':time.time()-t0});rep['renders']=rows;(O/'atmosphere-render-1615-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
