"""Native 7680px panorama color transfer to the source-constrained main façade plane.
Only six independent training poses, fixed world-space atlas; no holdout colors.
"""
from pathlib import Path
from PIL import Image
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-forward-source-1868';O=J/'signal-south-historic-body-atlas-1908';O.mkdir(exist_ok=True)
F=json.load(open(J/'signal-south-historic-body-tracks-1907/historic-body-track-public.json'));assert F['tracks']>=40;plane=F['planes'][0];assert plane['support']>=8 and plane['medianAbsResidualM']<.5
P=np.array(plane['centreXZ']);t=-np.array(plane['alongXZ']);n=np.array(plane['facingXZ']);cams={q['row']:q for q in json.load(open(A/'forward-cameras-public.json'))['views']};D=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz');cam=json.load(open(J/'west-full-feature-refine-1559/camera-list-1559-private.json'))
maskplan=json.load(open(J/'signal-historic-occlusion-1902/source-occlusion-samples-private.json'));train=[71,73,75,77,79,81];assert all(cams[i]['role']=='training'for i in train)
# Nominal atlas covers measured near-plane stretch and a few meters beyond source track support.
u0,u1,y0,y1=-34.5,12.,6.,34.1;W,H=420,254;U,Y=np.meshgrid(u0+(np.arange(W)+.5)/W*(u1-u0),y0+(np.arange(H)+.5)/H*(y1-y0));X=np.stack([P[0]+U*t[0],Y,P[1]+U*t[1]],-1)
def perspective(i,X):
 q=cams[i];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z
from PIL import ImageDraw
raw=[];valid=[];usable={}
for i in train:
 C=np.array(D['C'][i]);delta=X-C;norm=np.linalg.norm(delta,axis=2);ray=delta/norm[...,None];loc=ray@D['R'][i];th=np.arctan2(loc[...,0],-loc[...,2])%(2*np.pi);el=np.arcsin(np.clip(loc[...,1],-1,1))
 im=np.asarray(Image.open(J/'original-panoramas-1497'/f"{cam[i]['id']}.jpg").convert('RGB'));hh,ww=im.shape[:2];xx=th/(2*np.pi)*ww-.5;yy=(.5-el/np.pi)*hh-.5;rgb=np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='wrap')for k in range(3)],-1).astype(np.float32)/255;del im
 xy,z=perspective(i,X);xv,yv=xy.transpose(2,0,1);q=cams[i];m=Image.new('L',(q['W'],q['H']));ImageDraw.Draw(m).polygon(maskplan[str(i)]['polygon'],fill=255);region=map_coordinates(np.asarray(m),(yv,xv),order=0,mode='constant')>0
 r,g,b=rgb.transpose(2,0,1);lum=rgb.mean(2);sat=rgb.max(2)-rgb.min(2);cos=((C[[0,2]]-X[:,:,[0,2]])@n)/norm
 # Exclude source canopy, blue sky and glaring lamps; source colors are visibility-approximate until scene check.
 ok=region&(z>60)&(cos>.25)&(lum>.13)&(lum<.82)&(sat<.37)&~((g>r*.98)&(g>b*1.16)&(lum<.65))&~((b>r*1.17)&(b>.55))&~((r>.82)&(g>.63)&(b<.35))
 raw.append(rgb);valid.append(ok);usable[str(i)]=int(ok.sum());print(i,usable[str(i)],flush=True)
raw=np.array(raw);valid=np.array(valid)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.10);support=agree.sum(0)>=3
alpha=gaussian_filter(binary_erosion(support,iterations=1).astype(float),.75)*.96;color=np.clip(med*1.10,0,1);img=np.uint8(np.round(np.concatenate([color,alpha[...,None]],2)*255));Image.fromarray(img,'RGBA').transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(O/'body-native-atlas-private.png')
rep={'limits':'Actual native panoramas reprojected onto a training-only 9-track vertical plane estimate. Six training poses, >3 agreeing pixels; source lighting partially baked, foreground false support possible. No reserve photos. Geometry outside locally supported stretch remains inferred.','plane':plane,'centreXZ':P.tolist(),'alongXZ':t.tolist(),'facingXZ':n.tolist(),'uvBounds':[u0,u1,y0,y1],'atlasWH':[W,H],'trainingRows':train,'validByCamera':usable,'supportedTexels':int(support.sum()),'totalTexels':W*H,'alphaTexels':int((alpha>.35).sum()),'medianSupportedRGB':np.median(med[support],axis=0).tolist()if support.any()else None}
(O/'body-atlas-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
