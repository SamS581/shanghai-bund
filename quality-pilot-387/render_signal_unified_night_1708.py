"""Test the SAME CP847 local geography under selected CP844 night materials.
Two exact registered whole-photo color reserves, ordinary and translated
walking, plus clearly marked approximate nearby 2025 appearance view.
"""
import bpy,numpy as np,json,time,math
from pathlib import Path
from mathutils import Vector,Matrix
J=Path.cwd()/'quality-pilot-387/journey-expansion-1493';O=J/'signal-unified-modes-1708';A=J/'signal-native-night-1695';N=J/'signal-day-night-source-audit-1689/acquired-lighting-private';s=bpy.context.scene;cam=s.camera
s.world.cycles.sampling_method='MANUAL';s.world.cycles.sample_map_resolution=512;s.cycles.use_light_tree=False;s.render.use_simplify=True;s.cycles.texture_limit_render='1024';s.cycles.use_denoising=False;s.cycles.samples=24;s.cycles.adaptive_threshold=.15;s.render.use_persistent_data=True
for ob in s.objects:
 if ob.type=='MESH' and not ob.hide_render and ob.name.startswith(('873 ','921 ','1688 Gaodeng','1665 physical coherent near-context facade','1679 source constrained adjoining gable','1675 observed mature','1683 observed mature')):ob.hide_render=True
cam.data.sensor_width=36.;cam.data.sensor_fit='HORIZONTAL';cam.data.clip_end=5000;s.render.resolution_percentage=100;s.render.use_border=False;s.render.use_crop_to_border=False
def match(q):
 W,H=q['W'],q['H'];z=1024/max(W,H);s.render.resolution_x=round(W*z);s.render.resolution_y=round(H*z);cam.location=Vector(q['centerBlender']);cam.rotation_euler=Matrix((Vector(q['rightBlender']),-Vector(q['downBlender']),-Vector(q['forwardBlender']))).transposed().to_euler();cam.data.lens=36*q['fx']/W;cam.data.shift_x=(W/2-q['cx'])/W;cam.data.shift_y=(q['cy']-H/2)/W
def w(v):return Vector((float(v[0]),-float(v[2]),float(v[1])))
def walking(c,fw):
 cam.location=w(c);cam.rotation_euler=(w(c+fw)-cam.location).to_track_quat('-Z','Y').to_euler();cam.data.lens=24;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=900;s.render.resolution_y=600
rep={'geometry':'Exact selected CP847 stair/landing/static scenery, night mode generated from same geometry; no navigation updates','registeredReserves':['owner-night-01','owner-night-03'],'approximateReference':'One nearby actual 2025 Mapillary photo. Provider orientation and position only, no calibrated focal/height; qualitative appearance not geometric error benchmark.','actualViews':[]}
def render(label):
 s.render.filepath=str(O/(label+'-unified-night-quality.png'));t=time.time();bpy.ops.render.render(write_still=True);rep['actualViews'].append({'view':label,'seconds':time.time()-t,'resolution':[s.render.resolution_x,s.render.resolution_y]});(O/'unified-night-render-public.json').write_text(json.dumps(rep,indent=2))
d=json.load(open(A/'night-current-depth-private.json'));rows={q['name']:q for q in d['rows']}
for nm in d['reserve']:match(rows[nm]);render(nm)
cfg=json.load(open(J/'signal-river-landmarks-actual-1666/river-landmarks-public.json'));c=np.array(cfg['actualWalkingHeightCameraXYZ']);fw=np.array(cfg['targetXYZ'])-c
walking(c,fw);render('walk-east');walking(c+[-.45,0,-4.],fw);render('walk-translated');walking(c,np.array([-25.,-2.,5.]));render('walk-west')
# Provider nominal orientation only; Rodrigues conversion with mathutils
# rather than treating approximate pose as new registration.
raw=next(r for r in json.load(open(N/'api-acquisition-private.json'))['verified'] if r['file']=='night-1383524103208155.jpg');q=raw['metadata'];rv=Vector(q['computed_rotation']);Rot=Matrix.Rotation(rv.length,3,rv.normalized());B=Matrix(((-1.,0.,0.),(0.,0.,-1.),(0.,-1.,0.)));Q=Rot@B@Matrix.Diagonal(Vector((-1.,-1.,1.)))
orig=json.load(open(J/'checkpoint-733-journey-geographic-and-source.json'))['originWGS84'];lon,lat=q['computed_geometry']['coordinates'];p=np.array([(lon-orig['lon'])*orig['metersPerDegLon'],-1.25,(orig['lat']-lat)*orig['metersPerDegLat']])
cam.location=w(p);cam.rotation_euler=Matrix((w(Q.col[0]),-w(Q.col[1]),-w(Q.col[2]))).transposed().to_euler();cam.data.lens=36*.58;cam.data.shift_x=cam.data.shift_y=0;s.render.resolution_x=900;s.render.resolution_y=675;render('nominal-2025-night-reference')
