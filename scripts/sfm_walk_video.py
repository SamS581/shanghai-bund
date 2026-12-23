"""Sequential reconstruction from overlapping video frames, CPU COLMAP."""
import json,sys
from pathlib import Path
from PIL import Image,ImageDraw
import pycolmap as c
import numpy as np
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
mask=out/'masks';mask.mkdir(exist_ok=True)
for p in sorted(root.glob('*.jpg')):
 im=Image.open(p);w,h=im.size
 m=Image.new('L',(w,h),255);d=ImageDraw.Draw(m)
 # Keep static facade and road features, mask embedded title overlays and edges.
 d.rectangle((0,int(.88*h),w,h),fill=0)
 if int(p.stem)>=31:
  d.rectangle((int(.18*w),int(.53*h),int(.82*w),int(.90*h)),fill=0)
 d.rectangle((0,0,int(.015*w),h),fill=0);d.rectangle((int(.985*w),0,w,h),fill=0)
 m.save(mask/(p.name+'.png'))
db=out/'database.db'
if db.exists():db.unlink()
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.mask_path=str(mask)
extract=c.FeatureExtractionOptions();extract.max_image_size=1280;extract.num_threads=4;extract.sift.max_num_features=4096
c.extract_features(str(db),str(root),camera_mode=c.CameraMode.SINGLE,reader_options=reader,extraction_options=extract,device=c.Device.cpu)
match=c.FeatureMatchingOptions();match.num_threads=4;match.sift.max_ratio=.8;match.guided_matching=True
pair=c.SequentialPairingOptions();pair.overlap=8;pair.quadratic_overlap=True;pair.num_threads=4
c.match_sequential(str(db),matching_options=match,pairing_options=pair,device=c.Device.cpu)
options=c.IncrementalPipelineOptions();options.num_threads=4;options.min_model_size=3;options.mapper.init_min_num_inliers=65;options.mapper.init_min_tri_angle=2.;options.triangulation.min_angle=.75;options.triangulation.ignore_two_view_tracks=False;options.random_seed=2026
models=c.incremental_mapping(str(db),str(root),str(out/'sparse'),options=options)
print('models:',len(models),flush=True);results=[]
for id,r in models.items():
 print(id,r.summary(),flush=True);r.export_PLY(str(out/f'model-{id}.ply'))
 images=[{'name':im.name,'center':im.projection_center().tolist(),'pose':im.cam_from_world().matrix().tolist(),'camera':im.camera_id} for im in r.images.values() if im.has_pose]
 results.append(dict(model_id=id,registered_images=r.num_reg_images(),points=r.num_points3D(),mean_reprojection_error=r.compute_mean_reprojection_error(),images=images,cameras={str(k):{'model':str(v.model),'width':v.width,'height':v.height,'params':v.params.tolist()} for k,v in r.cameras.items()}))
(out/'results.json').write_text(json.dumps(results,indent=2))
