"""CPU COLMAP calibrated sparse reconstruction from the 6 old and 14 new
public DAY TRAIN candidate images only. Four new and four earlier complete
appearance reserves are absent from the database. Conservative masks remove
cloud sky, the high motion pedestrian band and selected close walkers.
Two focal-length groups retain provider radial intrinsics; visual
geographic alignment and independent validation follow. No photoreal claim."""
from pathlib import Path
import json,numpy as np,os,sys,time
from PIL import Image,ImageDraw
import pycolmap as C
p=Path('quality-pilot-387/north-context-1016/active-day-1104');d=p/'day-coverage-1342';o=d/'sfm-1349';o.mkdir(exist_ok=True)
S=[dict(q,folder='wp',label=f'old-{q["sourceIndex"]:02d}',path=str(p/'original-day-ground-1334'/q['filename'])) for q in json.load(open(p/'original-day-ground-1334/manifest-private.json'))]
for q in json.load(open(d/'promenade-original-1348/manifest-original-1348-private.json')):
 if q['role']!='train-candidate':continue
 group='wp' if q['sequence'].startswith('WpXS') else 'south'
 S.append(dict(q,folder=group,label=f'new-{q["sourceIndex"]:02d}',path=str(d/'promenade-original-1348'/q['file'])))
assert len(S)==20
W,H=2016,1512;groups={};rows=[]
for q in S:
 g=q['folder'];name=g+'/'+q['label']+'.jpg';f=o/'images'/name;f.parent.mkdir(parents=True,exist_ok=True);maskpath=o/'masks'/(name+'.png');maskpath.parent.mkdir(parents=True,exist_ok=True)
 im=Image.open(q['path']).convert('RGB').resize((W,H),Image.Resampling.LANCZOS)
 if not f.exists():im.save(f,quality=94)
 # Retain geometric textured architecture/tree and near pavement.
 # Static image strips are defined without observing reserve photographs.
 mask=Image.new('L',(W,H),0);dr=ImageDraw.Draw(mask);dr.rectangle((0,int(.25*H),W,int(.52*H)),fill=255);dr.rectangle((0,int(.73*H),W,H),fill=255)
 # Leave out near moving people in visually identified candidate frames.
 boxes={
  ('wp','new-04'):[(.54,.43,.79,.83)],('wp','new-05'):[(.54,.43,.80,.86)],('wp','new-06'):[(.47,.35,.77,1.)],
  ('wp','new-03'):[(.87,.45,1.,.86)],('wp','new-13'):[(0,.42,.16,.88),(.50,.48,.75,.86)],
  ('wp','old-03'):[(0,.43,.15,.84)],('wp','old-04'):[(.04,.43,.18,.84)],('wp','old-05'):[(.12,.42,.33,.90)],
  ('south','new-01'):[(0,.43,.10,.82)],('south','new-03'):[(0,.40,.10,.82)]}
 for a,b,c,e in boxes.get((g,q['label']),[]):dr.rectangle((int(a*W),int(b*H),int(c*W),int(e*H)),fill=0)
 # Remove flat sky color from upper static strip; retain real dark buildings
 # and leaf/stone contrast, not unsupported sky correspondence.
 a=np.asarray(im,'f4')/255;ma=np.array(mask);sky=(a.mean(2)>.60)&(a.max(2)-a.min(2)<.18);sky[int(.60*H):]=False;ma[sky]=0;Image.fromarray(ma).save(maskpath)
 k=q['metadata']['camera_parameters'];groups.setdefault(g,{'params':k,'names':[]});assert np.allclose(groups[g]['params'],k);groups[g]['names'].append(name)
 rows.append({'name':name,'id':q['id'],'role':'training-only','group':g,'maskPixels':int((ma>0).sum()),'sourceParameters':k,'oldIndex':q.get('sourceIndex') if q['label'].startswith('old') else None})
(o/'input-1349-private.json').write_text(json.dumps(rows,indent=2));assert len(rows)==20
db=o/'features.db';if_done=o/'features-complete.flag';match_done=o/'matches-complete.flag'
if not if_done.exists():
 if db.exists():db.unlink()
 for g,q in groups.items():
  f,k1,k2=q['params'];R=C.ImageReaderOptions();R.camera_model='RADIAL';R.camera_params=f'{f*W},{W/2},{H/2},{k1},{k2}';R.mask_path=o/'masks'
  E=C.FeatureExtractionOptions();E.num_threads=2;E.use_gpu=False;E.max_image_size=W;E.sift.max_num_features=7200;E.sift.first_octave=0;E.sift.peak_threshold=.004
  C.extract_features(db,o/'images',image_names=q['names'],camera_mode=C.CameraMode.SINGLE,reader_options=R,extraction_options=E,device=C.Device.cpu)
 with C.Database.open(db) as D:
  print('registered input images',D.num_images(),'cameras',D.num_cameras(),flush=True)
  assert D.num_images()==20 and D.num_cameras()==2
 if_done.write_text('complete')
if not match_done.exists():
 F=C.FeatureMatchingOptions();F.num_threads=2;F.use_gpu=False;F.sift.max_ratio=.78;G=C.TwoViewGeometryOptions();G.min_num_inliers=22;G.ransac.max_error=3.;G.ransac.num_threads=1
 C.match_exhaustive(db,matching_options=F,verification_options=G,device=C.Device.cpu);match_done.write_text('complete')
m=o/'models';m.mkdir(exist_ok=True);A=C.IncrementalPipelineOptions();A.num_threads=2;A.min_model_size=3;A.max_num_models=5;A.ba_refine_focal_length=False;A.ba_refine_extra_params=False;A.ba_refine_principal_point=False;A.mapper.abs_pose_refine_focal_length=False;A.mapper.abs_pose_refine_extra_params=False;A.mapper.init_min_tri_angle=1.8;A.mapper.init_min_num_inliers=45;A.mapper.abs_pose_min_num_inliers=25;A.mapper.filter_min_tri_angle=.65;A.triangulation.min_angle=.65;A.ba_local_max_num_iterations=18;A.ba_global_max_num_iterations=35;A.max_runtime_seconds=240;A.random_seed=1349
models=C.incremental_mapping(db,o/'images',m,options=A)
result=[]
for k,R in models.items():
 result.append({'model':int(k),'registeredImages':int(R.num_reg_images()),'points3D':int(R.num_points3D()),'meanReprojectionErrorPx':float(R.compute_mean_reprojection_error()),'imageNames':[x.name for x in R.images.values() if x.has_pose]})
rep={'trainingImages':len(rows),'calibratedCameraGroups':2,'heldoutImagesUsed':0,'models':result,'limits':'Relative sparse geometry only, no metric alignment, moving-object or scene integration claims. Camera intrinsics fixed to provider-calibrated radial values, masked static strips, CPU COLMAP.'};(o/'reconstruction-1349-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
