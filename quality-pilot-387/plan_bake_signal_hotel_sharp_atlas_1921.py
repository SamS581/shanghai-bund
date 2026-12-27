"""Native 7680px panorama color transfer to the source-constrained main façade plane.
Only six independent training poses, fixed world-space atlas; no holdout colors.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-hotel-sharp-atlas-1921';O.mkdir(exist_ok=True)
F=json.load(open(J/'signal-hotel-facade-tracks-1918/hotel-track-public.json'));assert F['tracks']>=40;plane=F['planes'][0];assert plane['support']>=8 and plane['medianAbsResidualM']<.5
P=np.array(plane['centreXZ']);t=-np.array(plane['alongXZ']);n=np.array(plane['facingXZ']);cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
polys={60:[(885,95),(900,30),(930,0),(1099,0),(1099,255),(1020,273),(890,291)],
63:[(857,70),(872,22),(893,0),(1099,0),(1099,200),(1030,232),(865,250)],
65:[(857,48),(880,0),(1099,0),(1099,180),(1030,210),(868,233)],
67:[(878,0),(1099,0),(1099,147),(1034,166),(892,202)],
71:[(971,0),(1099,0),(1099,220),(1050,239),(977,222)],
73:[(998,0),(1099,0),(1099,167),(1002,170)]}
train=[60,63,65,67,71,73];assert all(cams[i]['role']=='training'for i in train)
# Nominal atlas covers measured near-plane stretch and a few meters beyond source track support.
u0,u1,y0,y1=-9.5,10.,35.,62.;W,H=280,360;U,Y=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y0+(np.arange(H)+.5)/H*(y1-y0));X=np.stack([P[0]+U*t[0],Y,P[1]+U*t[1]],-1)
def perspective(i,X):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z
from PIL import ImageDraw
raw=[];valid=[];usable={};quality=[]
for i in train:
 C=np.array(D['C'][i]);delta=X-C;norm=np.linalg.norm(delta,axis=2);ray=delta/norm[...,None];loc=ray@D['R'][i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1))
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];xx=th/(2*np.pi)*ww-.5;yy=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='wrap')for k in range(3)],-1).astype(np.float32)/255;del im
 xy,z=perspective(i,X);xv,yv=xy.transpose(2,0,1);q=cams[i];m=Image.new('L',(q['W'],q['H']));ImageDraw.Draw(m).polygon(polys[i],fill=255);region=map_coordinates(np.asarray(m),(yv,xv),order=0,mode='constant')>0
 r,g,b=rgb.transpose(2,0,1);lum=rgb.mean(2);sat=rgb.max(2)-rgb.min(2);cos=((C[[0,2]]-X[:,:,[0,2]])@n)/norm
 # Exclude source canopy, blue sky and glaring lamps; source colors are visibility-approximate until scene check.
 ok=region&(z>30)&(cos>.25)&(lum>.13)&(lum<.82)&(sat<.37)&~((g>r*.98)&(g>b*1.16)&(lum<.65))&~((b>r*1.17)&(b>.55))&~((r>.82)&(g>.63)&(b<.35))
 raw.append(rgb);valid.append(ok);quality.append(float(np.median((cos/norm)[ok])) if ok.any() else 0.);usable[str(i)]=int(ok.sum());print(i,usable[str(i)],flush=True)
raw=np.array(raw);valid=np.array(valid)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.10);support=agree.sum(0)>=3
# One primary native training image preserves fine stone/window pixels rather than averaging misregistration.
# A texel is only eligible when the selected color is also supported by the other training photographs.
quality=np.array(quality);score=np.array([int((support&agree[k]).sum()) for k in range(len(train))])*quality
primary=int(np.argmax(score));selected=support&agree[primary];alpha=gaussian_filter(binary_erosion(selected,iterations=1).astype(float),.55)*.96;color=np.clip(raw[primary]*1.04,0,1);img=np.uint8(np.round(np.concatenate([color,alpha[...,None]],2)*255));Image.fromarray(img,'RGBA').transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(O/'hotel-sharp-native-atlas-private.png')
rep={'limits':'Primary native photograph selected by training coverage and geometric projected quality, only corroborated texels retained; actual native panorama reprojected onto a training-only 28-track vertical plane estimate. Six training poses, >3 agreeing pixels; source lighting partially baked, foreground false support possible. No reserve photos. Geometry outside locally supported stretch remains inferred.','plane':plane,'centreXZ':P.tolist(),'alongXZ':t.tolist(),'facingXZ':n.tolist(),'uvBounds':[u0,u1,y0,y1],'atlasWH':[W,H],'trainingRows':train,'validByCamera':usable,'supportedTexels':int(support.sum()),'primaryTrainingRow':train[primary],'primaryCorroboratedTexels':int(selected.sum()),'cameraSelectionScores':{str(i):float(v) for i,v in zip(train,score)},'totalTexels':W*H,'alphaTexels':int((alpha>.35).sum()),'medianSupportedRGB':np.median(med[support],axis=0).tolist()if support.any()else None}
(O/'hotel-sharp-atlas-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))

