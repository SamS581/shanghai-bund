"""Connected video pose reconstruction of an extended March 2026 Bund walk.
Retains overlapping images from the previous calibrated local reconstruction
so the longer SfM path can be tied back to the existing map."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
import pycolmap as c
p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('extended',type=Path);p.add_argument('out',type=Path);p.add_argument('--stride',type=int,default=2);a=p.parse_args()
out=a.out;out.mkdir(parents=True,exist_ok=True);images=out/'images';images.mkdir(exist_ok=True);masks=out/'masks';masks.mkdir(exist_ok=True)
# The earlier reconstruction used every odd-numbered 2 fps frame. Preserve
# a 2-second sequence of those exact input images for cross-model ties.
selected=[(f'a{i:03d}.jpg',a.previous/f'{i:03d}.jpg',i>=31) for i in range(9,64,4)]
files=sorted(a.extended.glob('*.jpg'))
selected.extend((f'b{int(f.stem):04d}.jpg',f,int(f.stem)<=8) for f in files[::a.stride])
for name,src,overlay in selected:
 im=Image.open(src).convert('RGB');im=im.resize((960,540),Image.Resampling.LANCZOS);im.save(images/name,quality=95)
 w,h=im.size;mask=Image.new('L',(w,h),255);d=ImageDraw.Draw(mask)
 # Keep static building and curb features, suppress title overlays and
 # the outer image border. Foreground visitors are handled by geometric
 # inlier estimation, not a claim of complete motion segmentation.
 d.rectangle((0,int(.91*h),w,h),fill=0)
 if overlay:d.rectangle((int(.12*w),int(.52*h),int(.89*w),int(.95*h)),fill=0)
 d.rectangle((0,0,int(.015*w),h),fill=0);d.rectangle((int(.985*w),0,w,h),fill=0)
 d.rectangle((0,0,int(.07*w),int(.06*h)),fill=0)
 mask.save(masks/(name+'.png'))
print('Selected',len(selected),'frames',flush=True)
db=out/'database.db'
if db.exists():db.unlink()
reader=c.ImageReaderOptions();reader.camera_model='SIMPLE_RADIAL';reader.mask_path=str(masks)
extract=c.FeatureExtractionOptions();extract.max_image_size=960;extract.num_threads=6;extract.sift.max_num_features=3500
c.extract_features(str(db),str(images),camera_mode=c.CameraMode.SINGLE,reader_options=reader,extraction_options=extract,device=c.Device.cpu)
match=c.FeatureMatchingOptions();match.num_threads=6;match.sift.max_ratio=.81;match.guided_matching=True
pair=c.SequentialPairingOptions();pair.overlap=6;pair.quadratic_overlap=True;pair.num_threads=6
c.match_sequential(str(db),matching_options=match,pairing_options=pair,device=c.Device.cpu)
opt=c.IncrementalPipelineOptions();opt.num_threads=6;opt.min_model_size=5;opt.mapper.init_min_num_inliers=55;opt.mapper.init_min_tri_angle=1.5;opt.triangulation.min_angle=.75;opt.triangulation.ignore_two_view_tracks=False;opt.random_seed=2026
models=c.incremental_mapping(str(db),str(images),str(out/'sparse'),options=opt)
results=[]
for i,r in models.items():
 print(i,r.summary(),flush=True);r.export_PLY(str(out/f'model-{i}.ply'))
 results.append(dict(model_id=i,registered_images=r.num_reg_images(),points=r.num_points3D(),mean_reprojection_error=r.compute_mean_reprojection_error(),images=[{'name':im.name,'center':im.projection_center().tolist(),'pose':im.cam_from_world().matrix().tolist(),'camera':im.camera_id} for im in r.images.values() if im.has_pose],cameras={str(k):{'model':str(v.model),'width':v.width,'height':v.height,'params':v.params.tolist()} for k,v in r.cameras.items()}))
(out/'results.json').write_text(json.dumps(results,indent=2))
