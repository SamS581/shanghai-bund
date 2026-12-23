"""CPU COLMAP incremental reconstruction of four attributed night photographs.
Input: original 01.jpg through 04.jpg; output: independent sparse model, database and stats.
Foreground/sky are broadly masked. Reduced initial ray-angle threshold is deliberate.
"""
import json,sys,math
from pathlib import Path
from PIL import Image,ImageDraw
import pycolmap as c
import numpy as np
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
mask=out/'masks';mask.mkdir(exist_ok=True);(out/'sparse').mkdir(exist_ok=True)
for p in sorted(root.glob('*.jpg')):
 im=Image.open(p);w,h=im.size;m=Image.new('L',(w,h),0);d=ImageDraw.Draw(m)
 d.rectangle((int(.035*w),int(.14*h),int(.97*w),int(.78*h)),fill=255);m.save(mask/(p.name+'.png'))
db=out/'database.db'
if db.exists():db.unlink()
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.mask_path=str(mask)
extract=c.FeatureExtractionOptions();extract.max_image_size=1800;extract.num_threads=4
c.extract_features(str(db),str(root),camera_mode=c.CameraMode.SINGLE,reader_options=reader,extraction_options=extract,device=c.Device.cpu)
match=c.FeatureMatchingOptions();match.num_threads=4;match.sift.max_ratio=.76;match.guided_matching=True
c.match_exhaustive(str(db),matching_options=match,device=c.Device.cpu)
options=c.IncrementalPipelineOptions();options.num_threads=4;options.min_model_size=2;options.mapper.init_min_num_inliers=60;options.mapper.init_min_tri_angle=3.;options.triangulation.min_angle=1.;options.triangulation.ignore_two_view_tracks=False;options.random_seed=2026
models=c.incremental_mapping(str(db),str(root),str(out/'sparse'),options=options)
print('models:',len(models),flush=True)
results=[]
for id,r in models.items():
 print(id,r.summary(),flush=True)
 r.export_PLY(str(out/f'model-{id}.ply'))
 results.append(dict(model_id=id,registered_images=r.num_reg_images(),points=r.num_points3D(),mean_reprojection_error=r.compute_mean_reprojection_error(),names=[im.name for im in r.images.values() if im.has_pose]))
(out/'results.json').write_text(json.dumps(results,indent=2))
