"""Actual archival visual candidate improved historic buildings immediately behind Signal
Tower. Exact old mapped proxies hidden only in this test. Multi-view dusk
source atlas used only on qualified Asia faces; poor Club support retained
as explicit physical fallback. No whole-scene projection."""
import bpy,bmesh,json,math,numpy as np,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_west_signal_fixtures_1588.py').read_text();exec(compile(src.split('rows=[];keys=')[0],'west1588','exec'));J=p/'journey-expansion-1493';D=J/'west-asia-club-facades-candidate';O=D/'actual-1598-archival';O.mkdir(exist_ok=True);a0=json.load(open(D/'geometry-archival-public.json'));A=np.load(D/'facade-geometry-archival-private.npz')
old=[]
for o1 in bpy.data.objects:
 if o1.name in ('solid building 178410323','solid building 178410325','solid east context 178410323','solid east context 178410325'):
  o1.hide_render=True;old.append(o1.name)
mats=[]
for i,q in enumerate(a0['materials']):
 m=m0('1596 '+q['name'],q['rgb'],q['roughness']);N=m.node_tree.nodes;L=m.node_tree.links;B=N.get('Principled BSDF')
 if i in (0,1,2,3,4,7,8,9,10,11,12,13):
  g=N.new('ShaderNodeNewGeometry');noise=N.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=32.;noise.inputs['Detail'].default_value=3.;L.new(g.outputs['Position'],noise.inputs['Vector']);mx=N.new('ShaderNodeMixRGB');L.new(noise.outputs['Fac'],mx.inputs[0]);c=np.array(q['rgb']);mx.inputs[1].default_value=(*(c*.76),1);mx.inputs[2].default_value=(*(np.minimum(c*1.12,1)),1);L.new(mx.outputs[0],B.inputs['Base Color']);bu=N.new('ShaderNodeBump');bu.inputs['Strength'].default_value=.24;bu.inputs['Distance'].default_value=.015;L.new(noise.outputs['Fac'],bu.inputs['Height']);L.new(bu.outputs[0],B.inputs['Normal'])
 # Club atlas not accepted by reserve evaluation; source color only where Asia.
 atlas=q.get('archivalVisualDuskToneAtlas') or (q.get('observedAtlas') if q.get('observedAtlas','').startswith('178410323') else None)
 if atlas:
  UV=N.new('ShaderNodeTexCoord');I=N.new('ShaderNodeTexImage');I.image=bpy.data.images.load(str(D/atlas));I.extension='CLIP';L.new(UV.outputs['UV'],I.inputs['Vector']);em=N.new('ShaderNodeEmission');L.new(I.outputs['Color'],em.inputs[0]);em.inputs[1].default_value=.92;mix=N.new('ShaderNodeMixShader');L.new(I.outputs['Alpha'],mix.inputs[0]);L.new(B.outputs[0],mix.inputs[1]);L.new(em.outputs[0],mix.inputs[2]);L.new(mix.outputs[0],N.get('Material Output').inputs[0])
 mats.append(m)
V=A['V'];F=A['F'];M=A['M'];U=A['UV'];me=bpy.data.meshes.new('1596 historic Asia and Club candidate physical geometry');me.from_pydata(np.stack([V[:,0],-V[:,2],V[:,1]],1).tolist(),[],F.tolist());me.update()
for m in mats:me.materials.append(m)
me.polygons.foreach_set('material_index',M.astype('i4'));UV=me.uv_layers.new(name='source face UV');UV.data.foreach_set('uv',U.astype('f4').ravel());ob1=bpy.data.objects.new(me.name,me);s.collection.objects.link(ob1)
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.resolution_x=768;s.render.resolution_y=576;s.render.resolution_percentage=100;s.render.use_persistent_data=False
cases={'signal-matched-dusk':200.,'asia-facing-dusk':160.,'asia-translated-dusk':175.};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else ['signal-matched-dusk','asia-facing-dusk'];rows=[]
for key in keys:
 sta=cases[key];po=pt(sta);C0=np.array([po[0],float(np.interp(sta,ST,YY))+1.65,po[1]]);target=np.array([a['axisXZ'][0],10.,a['axisXZ'][1]])if key.startswith('signal')else np.array([63.,12.,470.]);fw=target-C0;fw/=np.linalg.norm(fw);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_fit='HORIZONTAL';cam.data.sensor_width=36;cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;cam.data.clip_end=5000;s.render.filepath=str(O/(key+'.png'));bpy.context.view_layer.update();t=time.time();bpy.ops.render.render(write_still=True);row={'case':key,'actualRender':True,'cameraWorldM':C0.tolist(),'seconds':time.time()-t,'hiddenExactOldProxyObjects':old,'candidateFaces':len(F),'limits':'Sharp licensed archival rectified facades (Asia CC BY-SA4.0, Club CC0 by ScareCriterion12) tone-matched from training 2026 but not calibrated albedo; source dates differ. No real geometry behind archive images inferred, surrounding city incomplete.'};rows.append(row);(O/'report-1596-public.json').write_text(json.dumps(rows,indent=2));print(row,flush=True)
