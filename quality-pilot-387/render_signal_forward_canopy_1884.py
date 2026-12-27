"""Render linked physically grounded roadside trees constrained by training-only silhouette corridor.
Tree roots inferred only on the verified modeled lower stone strip, never in mapped carriageway.
No individual surveyed tree claim, no new walkable route."""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-forward-source-1868';O=J/'signal-forward-canopy-render-1884';O.mkdir(exist_ok=True);s=bpy.context.scene;c=s.camera;bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
plan=json.load(open(J/'signal-forward-canopy-plan-1882/canopy-plan-public.json'));support=json.load(open(J/'signal-forward-canopy-support-1883/canopy-support-public.json'));a=np.array(plan['mastOriginXZ']);t=np.array(plan['alongXZ']);n=np.array(plan['riverwardXZ']);cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']}
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(p,y):return np.array([p[0],y,p[1]])
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=20;s.cycles.adaptive_threshold=.13;s.render.use_persistent_data=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.clip_end=5000;s.render.resolution_percentage=100;c.data.shift_x=c.data.shift_y=0
crop=[465,125,1100,585];res=[74,78,82];rep={'limits':'Training-only approximate foliage visual hull and camera tracks guide linked existing physical tree meshes with spatial variation. Root support checked on generated lower stone strip, not surveyed planting beds. No new walkable route.','cropXYXY':crop,'reserves':res,'views':[],'placements':[]}
def look(i):
 q=cams[i];c.location=w(q['C']);c.rotation_euler=(w(q['target'])-c.location).to_track_quat('-Z','Y').to_euler();W,H=q['W'],q['H'];c.data.lens=36*q['F']/W;s.render.resolution_x=W;s.render.resolution_y=H;s.render.use_border=True;s.render.use_crop_to_border=True;x0,y0,x1,y1=crop;s.render.border_min_x=x0/W;s.render.border_max_x=x1/W;s.render.border_min_y=(H-y1)/H;s.render.border_max_y=(H-y0)/H
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'label':name,'seconds':time.time()-now});(O/'canopy-render-public.json').write_text(json.dumps(rep,indent=2))
for i in res:look(i);render(f'{i}-baseline')
# Linked meshes retain their validated intricate fine leaves and branches. Alternative A/B and rotation break obvious crown repetition.
pro={q['name']:q for q in support['prototypeMeshes']};pool={}
for typ in ['A','B']:
 br=bpy.data.objects[f'1820 connected tree {typ} branches'];lf=bpy.data.objects[f'1820 irregular tree {typ} lobed leaf sprays'];p=pro[br.name];root=np.array(p['estimatedRootXYZ']);maxY=max(p['bboxMaxXYZ'][1],pro[lf.name]['bboxMaxXYZ'][1]);pool[typ]=(br,lf,root,maxY-root[1])
pop=bpy.data.collections.new('1884 source-constrained forward roadside canopy context');s.collection.children.link(pop);rng=np.random.default_rng(1884)
for k,(q,audit) in enumerate(zip(plan['plan'],support['rows'])):
 assert q['stationM']==audit['stationM'];hits=[h for h in audit['hits']if h['surface'] and h['surface']['object']=='1656 continuous graded mapped terrain' and 'lower stone' in (h['surface']['material']or '') and h['d']>=2.75]
 if not hits:continue
 road=[h['d']for h in audit['hits']if h['surface'] and 'carriageway' in (h['surface']['material']or '')]
 limit=min(road)if road else max(h['d']for h in hits)+1.
 # Only the actual stone strip; keep trunks 1.6m away from road lane boundary.
 opts=[h for h in hits if h['d']<=limit-1.6 and h['d']<=6.75]
 if not opts:continue
 desired=min(q['rootInlandFromMastLineM'],limit-2.1,5.8)+float(rng.uniform(-.65,.5));h=min(opts,key=lambda v:abs(v['d']-desired));xz=np.array(h['xz']);gy=h['surface']['Y']
 typ=('A','B','A','B','B','A')[k%6];br,lf,root,height=pool[typ]
 # Ground and 92nd-percentile supported canopy top bound the shape; variable footprint within source corridor.
 top=q['observedHullY'][2]+rng.uniform(.45,1.25);zscale=float(np.clip((top-gy)/height,.62,1.16));wide=float(rng.uniform(.78,1.03));deep=float(rng.uniform(.78,1.12));ang=float(rng.uniform(-math.pi,math.pi))
 rot=Matrix.Rotation(ang,4,'Z');scale=Matrix.Diagonal((wide,deep,zscale,1));M=Matrix.Translation(w([xz[0],gy,xz[1]]))@rot@scale@Matrix.Translation(-w(root))
 new=[]
 for old in [br,lf]:
  ob=old.copy();ob.data=old.data;ob.name=f'1884 roadside {k:02} '+('branches'if old==br else 'leaves');pop.objects.link(ob);ob.matrix_world=M@old.matrix_world;ob.hide_render=False;ob.hide_set(False);new.append(ob.name)
 rep['placements'].append({'stationM':q['stationM'],'rootXZ':xz.tolist(),'rootY':gy,'inlandDistanceM':h['d'],'roadBoundaryInlandM':limit,'roadRootClearanceM':limit-h['d'],'prototype':typ,'scaleXYZ':[wide,deep,zscale],'rotationZ':ang,'topWorldY':float(gy+zscale*height),'trainingHullCells':q['hullCellCount'],'nearbyTrainingTracks':q['nearbyTrackCount'],'objects':new})
bpy.context.view_layer.update()
assert len(rep['placements'])>=12
rep['linkedPrototypeCount']=2;rep['inferredTreeCount']=len(rep['placements'])
for i in res:look(i);render(f'{i}-candidate')
# Walking view at source-grounded eye height. Optional visitors on only for contextual comparison, restored disabled for save.
deck=bpy.data.objects['1792 connected graded photographic-pattern stone deck'];xz=np.array([240.,582.3]);iv=deck.matrix_world.inverted();ok,p,no,idx=deck.ray_cast(iv@w([xz[0],9,xz[1]]),iv.to_3x3()@Vector((0,0,-1)),distance=30.);assert ok;gy=float((deck.matrix_world@p).z);C=xyz(xz,gy+1.65);target=C+np.array([.57*25,.65,.82*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.use_border=False;s.render.use_crop_to_border=False;s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;s.cycles.samples=32;render('eye-forward')
vis=bpy.data.collections['1862 optional locally density matched visitors'];vis.hide_render=False;vis.hide_viewport=False;bpy.context.view_layer.update();render('eye-forward-optional');vis.hide_render=True;vis.hide_viewport=True
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-forward-canopy-1884.blend'))
