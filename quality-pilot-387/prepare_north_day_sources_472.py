"""Six public day training photos looking north from two capture stations.
Predeclare conservative far-bank bands from the actual photos, subtract local
sky brightness and exclude identifiable lamp/near vegetation regions. No
owner photographs or heldout crops included."""
import json,numpy as np,cv2,math
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from pathlib import Path
p=Path('quality-pilot-387/north-day-sources-472');p.mkdir(exist_ok=True);d=Path('private-day-wide-306');m=json.load(open(d/'manifest.json'));O=np.asarray(m['worldOriginM']);rows=[]
# ROI polygon coordinates on 512x384 inspection crops. Right portions beyond
# actual north skyline are omitted because previous east bank has own textures.
rois={
'1230114052021873':[(200,185),(242,178),(314,148),(341,151),(348,176),(480,175),(480,203),(201,198)],
'1172774121316435':[(145,188),(186,173),(267,150),(287,155),(310,175),(397,174),(402,201),(143,200)],
'1417055902634148':[(140,187),(182,177),(244,150),(264,149),(279,174),(374,174),(379,198),(141,199)],
'727481023045182':[(131,188),(175,176),(254,140),(277,143),(291,175),(369,174),(375,204),(131,200)],
'1176973337497937':[(144,188),(187,178),(273,145),(298,147),(318,171),(400,174),(403,200),(144,200)],
'459553720548463':[(200,185),(247,171),(319,145),(344,148),(351,169),(500,176),(511,207),(200,201)],
}
lamps={'1230114052021873':[(350,156,363,205),(475,139,494,210)],'1172774121316435':[(302,155,315,204),(394,146,407,207)],'1417055902634148':[(363,151,377,203)],'727481023045182':[(303,135,320,212)],'1176973337497937':[(328,126,344,207)],'459553720548463':[(386,123,407,220)]}
for q in m['views']:
 if q.get('role')!='train' or q.get('provenance')!='public':continue
 id=str(q['photoId']).removeprefix('public-')
 if id not in rois:continue
 im=Image.open(d/'train/images'/q['name']).convert('RGB');w,h=im.size;rgb=np.asarray(im);sm=np.asarray(im.resize((512,384),Image.Resampling.BILINEAR)).astype('f4');val=sm.mean(2)
 mask=Image.new('L',(512,384));dr=ImageDraw.Draw(mask);dr.polygon(rois[id],fill=255)
 for v in lamps[id]:dr.rectangle(v,fill=0)
 roi=np.asarray(mask)>0
 # Fit local sky above the highest northern buildings; cloudy gradients are
 # gentle across the narrow horizon. Conservative darker-than-sky criterion.
 sky=np.percentile(val[150:166,:],80,axis=0);sky=cv2.GaussianBlur(sky[None,:],(51,1),0).ravel()
 alpha=roi&(val<sky[None,:]-27)&(np.max(sm,2)-np.min(sm,2)<36)
 alpha=cv2.morphologyEx(alpha.astype('u1'),cv2.MORPH_OPEN,np.ones((2,2),'u1'))
 a=cv2.resize(alpha*255,(w,h),interpolation=cv2.INTER_LINEAR);C=np.asarray(q['cameraWorldM']);qw,qx,qy,qz=q['quatWXYZ'];R=Rotation.from_quat([qx,qy,qz,qw]).as_matrix();assert np.linalg.norm(R@(C-O)+q['translation'])<1e-3
 K=np.asarray(q['K']);K=[float(K[0,0]/w),float(K[1,1]/h),float(K[0,2]/w),float(K[1,2]/h)];key=f'north-day-{len(rows)}';f=p/(key+'.png')
 Image.fromarray(np.dstack([rgb,a])).save(f,compress_level=4);rows.append({'key':key,'mode':'day','photoId':id,'sourceFile':str(f),'cameraWorldM':C.tolist(),'rotationWorldToCamera':R.tolist(),'intrinsicsNormalized':K,'imageSize':[w,h],'actualBuildingPixels':int((a>127).sum()),'source':'filipb / Mapillary CC BY-SA 4.0, source attribution per frozen 306 manifest','limits':'Manual distant building-only inspection bands; sky and lamps conservatively masked, geometry ID/depth still required.'})
assert len(rows)==6,len(rows);(p/'manifest.json').write_text(json.dumps({'sources':rows},indent=2));print([r['actualBuildingPixels'] for r in rows])
