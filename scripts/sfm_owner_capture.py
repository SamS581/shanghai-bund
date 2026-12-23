"""Camera-group-aware SfM for the owner's authorized Shanghai photographs.
Requires private prepared images/metadata from prepare_owner_capture.py.
Do not commit original photos, EXIF, or private metadata; only necessary,
reviewed architectural derivatives and aggregate calibration diagnostics.
"""
import argparse,json,math
from pathlib import Path
import numpy as np,pycolmap as c
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('prepared',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
meta=json.loads((a.prepared/'private-metadata.json').read_text());by={r['relativeImage']:r for r in meta}
# Exclude media from far-away legs of the trip, while retaining the whole
# Bund north/south context and opposite-bank observations for skyline work.
lat0,lon0=31.2397,121.48613;mx=111320*math.cos(math.radians(lat0))
def loc(r):return np.array([(r['gpsLon']-lon0)*mx,(lat0-r['gpsLat'])*111125]) if r['gpsLat'] is not None and r['gpsLon'] is not None else None
names=[r['relativeImage'] for r in meta if loc(r) is not None and -200<loc(r)[0]<250 and -700<loc(r)[1]<600]
db=a.output/'owner.db';db.unlink(missing_ok=True)
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL'
ex=c.FeatureExtractionOptions();ex.max_image_size=1600;ex.num_threads=5;ex.sift.max_num_features=5500
c.extract_features(str(db),str(a.prepared/'images'),image_names=names,camera_mode=c.CameraMode.PER_FOLDER,reader_options=reader,extraction_options=ex,device=c.Device.cpu)
# Initialize focal lengths from equivalent 35 mm diagonal FOV. One shared
# camera per group including actual lens, digital zoom and orientation.
# Use bundle adjustment to refine these starting priors later.
with c.Database.open(str(db)) as d:
 for im in d.read_all_images():
  cam=d.read_camera(im.camera_id);r=by[im.name];f=r.get('equivalent35MM')
  if f:
   prior=math.hypot(cam.width,cam.height)*f/math.hypot(36,24)
   cam.params=np.array([prior,cam.width/2,cam.height/2,0.]);cam.has_prior_focal_length=True;d.update_camera(cam)
# Match temporal, directional and spatial neighbors; allow wider baselines
# for skyline-facing frames. Camera grouping is not chronological ordering.
pairs=[]
for i,n in enumerate(names):
 r=by[n];P=loc(r)
 for j in range(i+1,len(names)):
  m=names[j];s=by[m];Q=loc(s);dist=np.linalg.norm(Q-P)
  heading=abs(((r['gpsDirection'] or 0)-(s['gpsDirection'] or 0)+180)%360-180)
  if (j-i<=4 and heading<115) or (dist<90 and heading<75) or (heading<25 and dist<330 and 45<(r['gpsDirection'] or 0)<140):pairs.append((n,m))
pairfile=a.output/'pairs.txt';pairfile.write_text('\n'.join(' '.join(q) for q in pairs)+'\n');print('Matching',len(pairs),'pairs across',len(names),'images',flush=True)
opt=c.ImportedPairingOptions();opt.match_list_path=pairfile
match=c.FeatureMatchingOptions();match.num_threads=5;match.guided_matching=True;match.sift.max_ratio=.82
c.match_image_pairs(str(db),matching_options=match,pairing_options=opt,device=c.Device.cpu)
opts=c.IncrementalPipelineOptions();opts.num_threads=5;opts.min_model_size=3;opts.mapper.init_min_num_inliers=35;opts.mapper.init_min_tri_angle=1.2;opts.triangulation.ignore_two_view_tracks=False;opts.triangulation.min_angle=.7;opts.random_seed=2026
models=c.incremental_mapping(str(db),str(a.prepared/'images'),str(a.output/'sparse'),options=opts)
out=[]
for i,r in models.items():
 r.export_PLY(str(a.output/f'points-{i}.ply'))
 out.append(dict(model=i,registered=r.num_reg_images(),points=r.num_points3D(),reprojection_px=r.compute_mean_reprojection_error(),cameras={str(k):dict(width=v.width,height=v.height,model=str(v.model),params=v.params.tolist()) for k,v in r.cameras.items()},views=[dict(name=im.name,center=im.projection_center().tolist(),pose=im.cam_from_world().matrix().tolist(),camera=im.camera_id) for im in r.images.values() if im.has_pose]))
 print(i,r.summary(),flush=True)
(a.output/'private-results.json').write_text(json.dumps(out,indent=2))
