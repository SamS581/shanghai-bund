"""Anonymous, source-density-informed gallery visitor layer, approximate historic
interior, no actual person tracking or asserted exact attendance. Existing metric
licensed HSRD scan collections only, preserve the candidate walk centreline."""
import bpy,json,numpy as np,math,time,sys
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_shanghai_fixture_materials_1632.py').read_text()
exec(compile(src.split("if 'fixture-after'in sys.argv")[0].replace("O=D7/'actual-1632'","O=D7/'actual-1634-setup'"),'fixture_base','exec'))
O=D7/'actual-1634-visitors';O.mkdir(exist_ok=True)
N=np.load(J/'shanghai-118f-single-skin-candidate/shanghai-118f-nav-candidate.npz');outer=N['outer_boundary'];inner=N['inner_boundary'];center=N['walk_centerline'];fy=float(N['walk_floor_y']);st=json.load(open(D7/'geometry-public.json'))['stations'];fp=np.array([np.array(x['centerWorld'])[[0,2]] for x in st]);
# Licensed scan source template names recorded in the preexisting project.
Dscan=json.load(open(p/'hsrd-481-template-report.json'));scan={r['collection']:bpy.data.collections.get(r['collection']) for r in Dscan['templates']};scan={k:v for k,v in scan.items() if v is not None};assert len(scan)>=5, list(scan)
assert all(c.all_objects for c in scan.values());rng=np.random.default_rng(1634);rows=[];occ=[];last=[]
# More people near the north-facing observation-glass section, consistent
# with the reference's historical crowd clustering. Counts are synthetic.
requested=sorted(set(list(range(1,144,7))+[22,24,26,28,30,32,34,36,38,40,41,43,45,46,48,50,52,54,56,58,60,62]))
viewcam=next(x for x in json.load(open(J/'shanghai-118f-single-skin-candidate/shanghai-118f-single-skin-public.json'))['cameras'].values() if x['panel']==35 and x['horizontalFovDeg']==76)
# Use validated existing wide station camera rather than implying photo calibration.
camcase=json.load(open(J/'shanghai-118f-single-skin-candidate/shanghai-118f-single-skin-public.json'))['cameras']['north-wide'];cc=np.array(camcase['cameraWorldM']);fw=np.array(camcase['forwardWorld']);cam.location=world(cc);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.lens=36/(2*math.tan(math.radians(camcase['horizontalFovDeg'])/2));cam.data.sensor_width=36;cam.data.shift_x=cam.data.shift_y=0
for mt in bpy.data.materials:
 if mt.use_nodes:
  for node in mt.node_tree.nodes:
   if node.type=='GROUP' and node.node_tree==grp:node.inputs['Camera Position'].default_value=cam.location
# Check actual support on populated gallery; avoid fixtures and clear main path.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();zs=[]
for i in requested:
 j=(i+1)%144;out=(outer[i]+outer[j])/2;inn=(inner[i]+inner[j])/2;normal=(inn-out)/np.linalg.norm(inn-out);tan=np.array([-normal[1],normal[0]])
 delta=float(rng.uniform(.74,1.28));pos=out+normal*delta+tan*rng.uniform(-.19,.19)
 if min(np.linalg.norm(fp-pos,axis=1))<.84:continue
 if occ and min(np.linalg.norm(np.array(occ)-pos,axis=1))<1.0:continue
 if np.linalg.norm(cc[[0,2]]-pos)<1.6:continue
 cd=float(min(np.linalg.norm(center-pos,axis=1)));radius=.48
 if cd-radius<1.45:continue
 # Ray to actual floor (do not blindly float foot contact at nominal level).
 o0=world([pos[0],fy+.50,pos[1]]);hit,where,nn,ix,hitobj,matrix=s.ray_cast(dg,o0,Vector((0,0,-1)),distance=1.0)
 if not hit or abs(where.z-fy)>.03 or not hitobj.name.startswith(('1609 actual 118F','1632 physical gallery')):continue
 choices=[a for a in sorted(scan) if a not in last[-2:]];name=choices[int(rng.integers(len(choices)))];col=scan[name];r=next(x for x in Dscan['templates'] if x['collection']==name)
 scale=float(rng.uniform(.93,1.05));outward=-normal;# generic template poses, rotate predominantly towards window; some conversational.
 yaw=float(math.atan2(-outward[1],outward[0])-math.pi/2+rng.uniform(-.30,.30)+(math.pi/2 if rng.random()<.20 else 0))
 obv=bpy.data.objects.new(f'1634 optional gallery visitor {len(rows):03d}',None);obv.instance_type='COLLECTION';obv.instance_collection=col;s.collection.objects.link(obv);obv.location=(float(pos[0]),float(-pos[1]),float(where.z+.002));obv.rotation_euler.z=yaw;obv.scale=(scale,)*3;obv.hide_render=False;occ.append(pos);last.append(name);zs.append(cd-radius)
 rows.append({'panel':i,'template':name,'positionM':[float(pos[0]),float(where.z),float(pos[1])],'estimatedBodyRadiusM':radius,'centerlineEdgeClearanceM':cd-radius,'actualFloor':hitobj.name,'footHeightResidualM':float(abs(where.z-fy-.004))})
rep={'source':'Digital Reality Lab HSRD-100 (CC BY 4.0)','credit':Dscan['credit'],'syntheticVisitorCount':len(rows),'uniqueTemplates':len(set(r['template'] for r in rows)),'minimumCenterlineEdgeClearanceM':min(zs) if zs else None,'minimumCenterSeparationM':min(np.linalg.norm(x-y) for i,x in enumerate(occ) for y in occ[i+1:]) if len(occ)>1 else None,'placements':rows,'camera':camcase,'limits':'Historical photo-informed clustering, wholly generic anonymous static visitor poses, not a recreation of exact individuals, attendance or movement. Scan shapes may be imperfect. Geometric candidate centerline only, not certified public navigation.'}
(O/'gallery-visitors-audit-public.json').write_text(json.dumps(rep,indent=2));print('1634 visitors',len(rows),rep['uniqueTemplates'],rep['minimumCenterlineEdgeClearanceM'],flush=True);assert len(rows)>=15
s.cycles.samples=20;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.06;s.render.filepath=str(O/'north-wide-visitors.png');t=time.time();bpy.ops.render.render(write_still=True);rep['actualRender']=True;rep['seconds']=time.time()-t;(O/'gallery-visitors-audit-public.json').write_text(json.dumps(rep,indent=2));print('1634 finished',flush=True)
