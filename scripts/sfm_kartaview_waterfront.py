"""Register processed, privacy-blurred public KartaView sequence 2924414.
License: CC BY-SA 4.0 for imagery/appearance-bearing derived geometry.
Usage: PYTHONPATH=... python scripts/sfm_kartaview_waterfront.py INPUT OUTPUT
Input: 2924414-NNN.jpg files (processed API imageProcUrl records).
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps
import pycolmap as c
p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
images=a.output/'images';images.mkdir(exist_ok=True)
for path in sorted(a.input.glob('2924414-*.jpg')):
 im=ImageOps.exif_transpose(Image.open(path)).convert('RGB');im.thumbnail((1400,1400),Image.Resampling.LANCZOS);im.save(images/path.name,quality=95)
db=a.output/'database.db';db.unlink(missing_ok=True)
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.default_focal_length_factor=.85
ex=c.FeatureExtractionOptions();ex.max_image_size=1400;ex.num_threads=3;ex.sift.max_num_features=5000
c.extract_features(str(db),str(images),camera_mode=c.CameraMode.SINGLE,reader_options=reader,extraction_options=ex,device=c.Device.cpu)
match=c.FeatureMatchingOptions();match.num_threads=3;match.guided_matching=True;match.sift.max_ratio=.82
c.match_exhaustive(str(db),matching_options=match,device=c.Device.cpu)
opts=c.IncrementalPipelineOptions();opts.num_threads=3;opts.min_model_size=3;opts.mapper.init_min_num_inliers=35;opts.mapper.init_min_tri_angle=1.5;opts.triangulation.ignore_two_view_tracks=False;opts.triangulation.min_angle=.8;opts.random_seed=2026
models=c.incremental_mapping(str(db),str(images),str(a.output/'sparse'),options=opts)
out=[]
for i,r in models.items():
 r.export_PLY(str(a.output/f'points-{i}.ply'))
 print(i,r.summary(),flush=True)
 out.append(dict(model=i,registered=r.num_reg_images(),points=r.num_points3D(),reprojection_px=r.compute_mean_reprojection_error(),cameras={str(k):dict(width=v.width,height=v.height,model=str(v.model),params=v.params.tolist()) for k,v in r.cameras.items()},views=[dict(name=im.name,center=im.projection_center().tolist(),pose=im.cam_from_world().matrix().tolist(),camera=im.camera_id) for im in r.images.values() if im.has_pose]))
(a.output/'results.json').write_text(json.dumps(out,indent=2))
