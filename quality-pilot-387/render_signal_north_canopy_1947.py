"""Training-bounded physical mature canopy using existing branch-linked leaf prototypes.
Six inferred roots on actual mapped lower terrain, source hull crown extents; no exact tree survey.
Keep current selected geometry/materials and walking envelope. Fresh local source57 actual check.
"""
import bpy,numpy as np,json,time,math,shutil
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';A=J/'signal-north-vegetation-1946';O=J/'signal-north-canopy-render-1947';O.mkdir(exist_ok=True);S=J/'signal-reintegrated-context-1941';L=J/'signal-north-paving-1945'
R=json.load(open(A/'north-canopy-root-plan-public.json'));I=json.load(open(A/'north-vegetation-inventory-public.json'));Q=json.load(open(S/'north-context-reserve57-public.json'));s=bpy.context.scene;c=s.camera
def w(p):return Vector((p[0],-p[2],p[1]))
def xyz(v):return np.array([v.x,v.z,-v.y])
origin=np.asarray(R['originXZ']);t=np.asarray(R['alongXZ']);n=np.asarray(R['acrossXZ']);rng=np.random.default_rng(1947)
rep={'limits':'Source mask coarse visual hull and actual modeled terrain root checks bound six inferred mature trees. Reuse intricately modeled original branch/leaf meshes with varied scales/rotations; individual tree trunk positions/topology inferred. No local reserve57 fit. Upper walk and original geometry unchanged.','placements':[],'views':[]}
s.render.resolution_percentage=100;s.render.use_border=s.render.use_crop_to_border=False;c.data.sensor_width=36;c.data.sensor_fit='HORIZONTAL';c.data.shift_x=c.data.shift_y=0;s.cycles.samples=24;s.cycles.adaptive_threshold=.12;s.cycles.use_denoising=False;s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=True;s.render.use_simplify=True;s.cycles.texture_limit_render='1024'
def render(name):
 s.render.filepath=str(O/(name+'.png'));now=time.time();bpy.ops.render.render(write_still=True);rep['views'].append({'view':name,'seconds':time.time()-now});(O/'north-canopy-render-public.json').write_text(json.dumps(rep,indent=2))
# Same prior selected baseline corrected material source57 and same translated eye.
shutil.copy2(S/'dusk-magnolia-refined.png',O/'source57-baseline.png');shutil.copy2(L/'eye-baseline.png',O/'eye-baseline.png')
pool={}
for typ in ['A','B']:
 br=bpy.data.objects[f'1820 connected tree {typ} branches'];lf=bpy.data.objects[f'1820 irregular tree {typ} lobed leaf sprays'];V=np.asarray([tuple(br.matrix_world@v.co)for v in br.data.vertices]);z=V[:,2].min();root=V[V[:,2]<z+.23].mean(0);B=np.asarray([tuple(lf.matrix_world@Vector(v))for v in lf.bound_box]);height=float(B[:,2].max()-root[2]);pool[typ]=(br,lf,Vector(root),height,B)
col=bpy.data.collections.new('1947 northern source-supported roadside trees');s.collection.children.link(col)
for k,plan in enumerate(R['plans']):
 if plan['stationQ']>0 or plan['sourceHullVoxels']<250:continue
 opts=plan['groundOptions'];best=plan['selected']
 if not best:continue
 # Avoid placing new trunk directly inside an old shrub if alternative landward point is close.
 noShrub=[o for o in opts if (o['topSurface'] is None or not any(x in o['topSurface']['object'].lower()for x in ('shrub','hedge'))) and 'lower stone' in o['ground']['material'].lower()]
 if noShrub:best=min(noShrub,key=lambda x:abs(x['rootAcross']-best['rootAcross']))
 if 'lower stone' not in best['ground']['material'].lower():continue
 br,lf,root,H,B=pool[('A','B','B','A','B','A')[k%6]];q=plan['stationQ'];targetTop=float(plan['hullLocal10_50_90'][2][2]);ground=float(best['ground']['Y']);height=targetTop-ground;zscale=float(np.clip(height/H,.48,.84));wide=float(np.clip(.82*zscale/.65,.50,.90));deep=float(wide*rng.uniform(.88,1.12));angle=float(rng.uniform(-math.pi,math.pi));rootPos=w([best['xz'][0],ground,best['xz'][1]])
 transform=Matrix.Translation(rootPos)@Matrix.Rotation(angle,4,'Z')@Matrix.Diagonal((wide,deep,zscale,1))@Matrix.Translation(-root)
 # Exact trunk clearance and bounding overhang checks at walking path. Canopy extends
 # over edge only above roughly 2.2m above modeled path; shrink if low bounds overlap.
 B0=np.asarray([xyz(transform@Vector(v))for v in B]);ac=(B0[:,[0,2]]-origin)@n;section=min(I['upperPathSections'],key=lambda d:abs(d['southQ']-q));edge=section['acrossMinMax'][1];floor=section['surfaceYMedian']
 if ac.min()<edge+.35 and B0[:,1].min()<floor+2.2:
  # Reduce both horizontal scales until low bound clears physical walking edge.
  factor=max(.55,min(.9,(best['rootAcross']-edge-.55)/max(best['rootAcross']-ac.min(),.01)));wide*=factor;deep*=factor;transform=Matrix.Translation(rootPos)@Matrix.Rotation(angle,4,'Z')@Matrix.Diagonal((wide,deep,zscale,1))@Matrix.Translation(-root)
  B0=np.asarray([xyz(transform@Vector(v))for v in B]);ac=(B0[:,[0,2]]-origin)@n
 if ac.min()<edge+.1 and B0[:,1].min()<floor+2.2:continue
 names=[]
 for old,kind in [(br,'branches'),(lf,'leaves')]:
  o=old.copy();o.data=old.data;o.name=f'1947 inferred northern tree {k:02d} {kind}';col.objects.link(o);o.matrix_world=transform@old.matrix_world;o.hide_render=False;o.hide_viewport=False;o.hide_set(False);names.append(o.name)
 rep['placements'].append({'stationQ':q,'rootXYZ':[best['xz'][0],ground,best['xz'][1]],'actualTerrain':best['ground']['material'],'rootClearanceM':best['clearanceFromRaisedWalkM'],'canopyMinAcross':float(ac.min()),'canopyLowestY':float(B0[:,1].min()),'sourceHullTargetTopY':targetTop,'scale':[wide,deep,zscale],'names':names})
assert len(rep['placements'])>=4,rep['placements']
bpy.context.view_layer.update();c.location=w(Q['C']);c.rotation_euler=(w(Q['target'])-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=Q['W'];s.render.resolution_y=Q['H'];c.data.lens=36*Q['F']/Q['W'];render('source57-candidate')
# True eye from earlier baseline, unchanged head orientation and ground; not photo pose.
r0=json.load(open(L/'north-native-paving-public.json'));C=np.array(r0['eyeXYZ']);target=C+np.array([-.50*25,.3,-.86*25]);c.location=w(C);c.rotation_euler=(w(target)-c.location).to_track_quat('-Z','Y').to_euler();s.render.resolution_x=960;s.render.resolution_y=600;c.data.lens=36*620/1050;render('eye-candidate')
bpy.ops.file.pack_all();bpy.ops.wm.save_as_mainfile(filepath=str(O/'signal-dusk-north-canopy-1947.blend'))
