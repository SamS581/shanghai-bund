"""Reconstruction of Soramimi's 2015 CC BY-SA 4.0 promenade photo sequence.

Input: original files indexed by the source manifest, documented in
data/reconstruction/promenade-photos-sfm.json. Use lawfully downloaded originals,
not screenshots from videos. All appearance-bearing derivatives keep CC BY-SA 4.0.
"""
import argparse,json
from pathlib import Path
from PIL import Image,ImageOps
import pycolmap as c

p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True);images=a.output/'images';images.mkdir(exist_ok=True)
names=[0,1,5,6,7,8,9,10,11,12,13,14]
for i in names:
    src=a.input/f'{i:03}.jpg'
    if not src.is_file(): continue
    im=ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    im.thumbnail((1200,1200),Image.Resampling.LANCZOS)
    # Preserve EXIF focal-length metadata if available, but rescaled orientation
    # and dimensions are represented by the actual intermediate image.
    im.save(images/src.name,quality=96)
db=a.output/'database.db';db.unlink(missing_ok=True)
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.default_focal_length_factor=0.9167
extract=c.FeatureExtractionOptions();extract.max_image_size=1200;extract.num_threads=2;extract.sift.max_num_features=3500
c.extract_features(str(db),str(images),camera_mode=c.CameraMode.SINGLE,reader_options=reader,extraction_options=extract,device=c.Device.cpu)
match=c.FeatureMatchingOptions();match.num_threads=2;match.guided_matching=False;match.sift.max_ratio=.84
c.match_exhaustive(str(db),matching_options=match,device=c.Device.cpu)
opts=c.IncrementalPipelineOptions();opts.num_threads=3;opts.min_model_size=3;opts.mapper.init_min_num_inliers=35;opts.mapper.init_min_tri_angle=1.5;opts.triangulation.ignore_two_view_tracks=False;opts.triangulation.min_angle=.8;opts.random_seed=2026
models=c.incremental_mapping(str(db),str(images),str(a.output/'sparse'),options=opts)
out=[]
for i,r in models.items():
    r.export_PLY(str(a.output/f'points-{i}.ply'))
    print(i,r.summary(),flush=True)
    out.append(dict(model=i,registered=r.num_reg_images(),points=r.num_points3D(),reprojection_px=r.compute_mean_reprojection_error(),
                    cameras={str(k):dict(width=v.width,height=v.height,model=str(v.model),params=v.params.tolist()) for k,v in r.cameras.items()},
                    views=[dict(name=im.name,center=im.projection_center().tolist(),pose=im.cam_from_world().matrix().tolist(),camera=im.camera_id) for im in r.images.values() if im.has_pose]))
(a.output/'results.json').write_text(json.dumps(out,indent=2))
