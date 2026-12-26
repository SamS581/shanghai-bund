"""Actual source-informed Fudu upper route context: exact mapped low
cafe and restaurant roof-terrace hypothesis, and one scoped hide-only
unidentified tall proxy. No current tenant/access or measured roof grade
claim. Preserve candidate path and previously selected west experience."""
import bpy,json,numpy as np,math,time,sys,bmesh
from pathlib import Path
from mathutils import Vector
p=Path.cwd()/'quality-pilot-387';src=(p/'render_fudu_both_bank_layers_1623.py').read_text()
exec(compile(src.split('# Execute same actual floor-ray')[0].replace('fudu-actual-1623','fudu-actual-1625'),'fudu1623_setup','exec'))
J=p/'journey-expansion-1493';D5=J/'pudong-binjiang-glass-cafe-candidate';D6=J/'pudong-fucheng-restaurant-green-roof-candidate';O=J/'fudu-named-landmarks-1625';O.mkdir(exist_ok=True)
caf=json.load(open(D5/'mapped-glass-cafe-public.json'));roof=json.load(open(D6/'fucheng-restaurant-green-roof-public.json'));slab_id='23eb4ba8-fa08-4dc6-8f2b-b469717ab83a';slab_ring=np.array([[757.3744898394,379.3451800001],[759.8587713594,376.8849041298],[752.6914764001,369.6821960399],[750.2071948802,372.1424719098]])
up=np.load(D4/'upper-291m-greenway-rounded-centerline.npz');U=up['xz'];i0=40;dv=U[i0+20]-U[i0];C0=np.array([U[i0,0],float(up['Y'][0])+1.65,U[i0,1]]);fw0=np.array([dv[0],-.12*np.linalg.norm(dv),dv[1]]);fw0/=np.linalg.norm(fw0);cam=s.camera;cam.location=world(C0);cam.rotation_euler=world(fw0).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.
# Identify actual old first hits from prior same camera; map-plan evidence
# alone is not an actual object hit.
for ob in bpy.context.scene.objects:
 if ob.hide_render:
  try:ob.hide_set(True)
  except RuntimeError:pass
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get()
def pixels():
 records=[]
 for x in [270,310,339,460,540,600]:
  for y in [82,112,160,184,215]:
   f=768*23/36;ray=cam.rotation_euler.to_matrix()@Vector(((x-383.5)/f,(215.5-y)/f,-1));ray.normalize()
   hit,pt,n,i,ob,_=s.ray_cast(dg,cam.location,ray,distance=2000)
   records.append({'pixel':[x,y],'name':ob.name if hit else 'no-hit','distanceM':float((pt-cam.location).length)if hit else None})
 return records
before=pixels();hidden2=[]
# exact named source/map building identifiers only. Slab is hide-only,
# no invented identity or replacement volume.
ids=set([caf['osmBuildingWay'],caf['overtureBuildingID'],str(roof['osmRelation']),str(roof['outerWay']),roof['overtureBuildingID'],slab_id])
names=set([z for q in ids for z in (q,'ovt-'+q,'rel-'+q,'relation-'+q)])
for ob in bpy.context.scene.objects:
 if ob.type=='MESH' and any(ob.name==pre+z for pre in ['solid east context ','solid building '] for z in names):
  ob.hide_render=True;ob.hide_set(True);hidden2.append(ob.name)
# Conservative exact footprint testing on broad generic merged city mesh;
# preserve courtyard, other mapped building objects and outside triangles.
def contains(points,poly,buff=.7):
 x,y=points.T;inside=np.zeros(len(points),bool);distance=np.full(len(points),np.inf)
 for a0,b0 in zip(poly,np.roll(poly,-1,axis=0)):
  d=b0-a0;u=np.clip(((points-a0)*d).sum(1)/max((d*d).sum(),1e-12),0,1);distance=np.minimum(distance,np.linalg.norm(points-a0-u[:,None]*d,axis=1));inside^=((a0[1]>y)!=(b0[1]>y))&(x<(b0[0]-a0[0])*(y-a0[1])/(b0[1]-a0[1]+1e-12)+a0[0])
 return inside|(distance<=buff)
mesh0=bo.data;mesh0.calc_loop_triangles();VV=np.array([tuple(bo.matrix_world@v.co)for v in mesh0.vertices],'f4');V0=np.stack([VV[:,0],VV[:,2],-VV[:,1]],1);F0=np.array([list(t.vertices)for t in mesh0.loop_triangles],'i4');M0=np.array([t.material_index for t in mesh0.loop_triangles],'i4');X=V0[:,[0,2]];rm=np.zeros(len(F0),bool);removed={}
for key,ring,hole in [('cafe',np.array(caf['exactFootprintXZ']),None),('low roof relation',np.array(roof['exactOuterXZ']),np.array(roof['exactInnerHoleXZ'])),('unidentified slab',slab_ring,None)]:
 ii=np.flatnonzero((X>=ring.min(0)-.71).all(1)&(X<=ring.max(0)+.71).all(1)&(V0[:,1]<35));m=np.zeros(len(X),bool);tested=contains(X[ii],ring,.7)
 if hole is not None:tested &= ~contains(X[ii],hole,.01)
 m[ii]=tested;rr=m[F0].all(1);rm|=rr;removed[key]=int(rr.sum())
if rm.any():
 old=bo;oldmesh=old.data;bm=list(oldmesh.materials);bpy.data.objects.remove(old,do_unlink=True);bpy.data.meshes.remove(oldmesh);bo=import_mesh({'V':V0,'F':F0[~rm],'M':M0[~rm]},'1625 broad exact named footprints candidate overlap removed',bm,True)
del V0,F0,M0,VV
# Actual physical cafe and source-gated hedge style; low roof candidate
# 2cm below same-level public bypass for numerical draw separation, not
# a claim of vertical survey. Optional tenant frontage withheld.
cm=physical('source-observed cafe',caf['materials']);rmats=physical('hypothesized green roof',roof['materials'])
new2=[meshload(D5/'mapped-glass-cafe-single-storey.npz','1625 mapped glass cafe low source-informed exterior',cm),meshload(D5/'optional-photo-style-sentinel-gated-cafe-hedges.npz','1625 coarse source-gated cafe hedges',cm),meshload(D6/'fucheng-exact-low-roof-shell-unselected.npz','1625 Fucheng low source-gated roof hypothesis',rmats)]
bpy.data.objects['1625 Fucheng low source-gated roof hypothesis'].location.z=-.02
# Source-based hedges use actual modeled geometry, no made-up canopy.
bpy.context.view_layer.update();dg=bpy.context.evaluated_depsgraph_get();after=pixels()
floor=[]
for i in np.linspace(0,len(U)-1,73).astype(int):
 hit,pt,n,idx,ob,_=s.ray_cast(dg,world([U[i,0],up['Y'][i]+1.65,U[i,1]]),Vector((0,0,-1)),distance=2.2);floor.append({'stationM':float(up['station'][i]),'name':ob.name if hit else 'no-hit','Y':float(pt.z)if hit else None})
rep={'oldExactContextsHidden':hidden2,'oldMappedGenericTrianglesRemoved':removed,'newCandidates':new2,'sourceCameraPixelHitsBefore':before,'sourceCameraPixelHitsAfter':after,'upperFloorRayTests':floor,'roofDrawSeparationM':-.02,'limits':'Cafe exterior design based on dated source images and exact mapped footprint; current tenant and details unverified. Low partly buried roof hypothesized from operator/park function, paths and broad Sentinel cover, no measured grade or courtyard access. Slab hidden only as diagnostic due unverified generic height; not evidence no building exists. No route grade/access or lifelike assertion.'};(O/'audit-1625-public.json').write_text(json.dumps(rep,indent=2));from collections import Counter;print({**rep,'sourceCameraPixelHitsBefore':Counter(x['name']for x in before),'sourceCameraPixelHitsAfter':Counter(x['name']for x in after),'upperFloorRayTests':Counter(x['name']for x in floor)},flush=True)
# same camera plus actual closer café perspective along upper candidate.
C1=np.array([712.985858,.58,324.563540]);fw1=np.array([-.997822703,-.054917001,-.036523644])
cases={'upper-public-bypass-day':(C0,fw0),'cafe-close-day':(C1,fw1)};keys=sys.argv[sys.argv.index('--')+1:]if '--'in sys.argv else list(cases);rows=[]
s.cycles.samples=12;s.cycles.use_denoising=False;s.cycles.adaptive_threshold=.075
for key in keys:
 c,fw=cases[key];cam.location=world(c);cam.rotation_euler=world(fw).to_track_quat('-Z','Y').to_euler();cam.data.sensor_width=36;cam.data.sensor_fit='HORIZONTAL';cam.data.lens=23.;cam.data.shift_x=cam.data.shift_y=0.;s.render.filepath=str(O/(key+'.png'));t=time.time();bpy.ops.render.render(write_still=True);rows.append({'case':key,'cameraWorldM':c.tolist(),'forwardWorld':fw.tolist(),'actualRender':True,'seconds':time.time()-t});rep['renders']=rows;(O/'audit-1625-public.json').write_text(json.dumps(rep,indent=2));print(rows[-1],flush=True)
