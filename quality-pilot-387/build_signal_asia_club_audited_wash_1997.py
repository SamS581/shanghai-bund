"""Render-local architectural lighting using pre-audited unobstructed
mount/aim rays and native warm-white parametric spots. Source design
references constrain the look, not actual fixture placement or power."""
from pathlib import Path
import bpy,json,math,sys
from mathutils import Vector
R=Path.cwd()/'quality-pilot-387/journey-expansion-1493/signal-near-rail-1967';s=bpy.context.scene;deps=bpy.context.evaluated_depsgraph_get();variant=sys.argv[-1];assert variant in ('narrow','layered')
Q=json.loads((R/'asia-club-wash-candidates-private.json').read_text());rep=[]
for p in Q:
 if variant=='narrow' and p['level']!='upper':continue
 loc=Vector(p['loc']);target=Vector(p['target']);direction=target-loc;dist=direction.length
 hit,l,n,ix,o,ma=s.ray_cast(deps,loc,direction.normalized(),distance=dist+1.5)
 if not hit or not o.name.startswith('1651 Asia and Club licensed reference geometry')or (l-loc).length/dist<.72:continue
 angle=13 if p['level']=='upper' else 17
 power=(1900. if variant=='narrow' else 1700.) if p['level']=='upper' else 1250.
 name=f'1997 audited warm historic {variant} {p["wall"]}-{p["station"]}-{p["level"]}'
 d=bpy.data.lights.new(name,'SPOT');d.energy=power;d.spot_size=math.radians(angle);d.spot_blend=.60;d.shadow_soft_size=.14;d.color=(1,1,1);d.use_nodes=True
 nt=d.node_tree;em=next(x for x in nt.nodes if x.type=='EMISSION');bb=nt.nodes.new('ShaderNodeBlackbody');bb.inputs['Temperature'].default_value=2700.;nt.links.new(bb.outputs['Color'],em.inputs['Color'])
 ob=bpy.data.objects.new(name,d);s.collection.objects.link(ob);ob.location=loc;ob.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
 rep.append({'wall':p['wall'],'station':p['station'],'level':p['level'],'beamDegrees':angle,'colorTemperatureK':2700,'inferredRenderEnergyW':power,'rayHitDistanceM':float((l-loc).length)})
assert len(rep)>=10,len(rep)
(R/f'asia-club-audited-wash-{variant}-public.json').write_text(json.dumps({'limits':'Native parametric reference beam angles; inferred model mount, aim and render power. No exact installed lighting or electrical consumption claim, no proprietary IES redistribution. No change to sky/exposure or existing lights.','sourceReferences':['https://www.fmsp.com/projects/shanghai-bund/','https://www.signify.com/global/our-company/news/press-releases/2019/20190321-signify-illuminates-shanghai-bund-with-tunable-white-led-to-show-historic-buildings-in-the-best-light'],'addedLightCount':len(rep),'variant':variant,'lights':rep},indent=2));print('AUDITED LOCAL LIGHTS',len(rep),flush=True)
bpy.context.preferences.filepaths.save_version=0;bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(R/f'signal-night-asia-club-audited-wash-{variant}-1997-trial.blend'))
