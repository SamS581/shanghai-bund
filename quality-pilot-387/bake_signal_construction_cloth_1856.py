"""Fixed planar cloth reflectance from six training photos; no holdout colors.
Corroboration rejects blue sky, traffic, leaves, and shadows. Unsupported regions retain physical material."""
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np,json,warnings
from scipy.ndimage import map_coordinates,binary_erosion,gaussian_filter
J=Path('quality-pilot-387/journey-expansion-1493');A=J/'signal-adjacent-construction-source-1853';O=J/'signal-adjacent-construction-cloth-1856';O.mkdir(exist_ok=True)
fit=json.load(open(J/'signal-adjacent-construction-fit-1854/construction-cloth-fit-public.json'));P={k:np.array(v)for k,v in fit['pointsXYZ'].items()};cams={q['row']:q for q in json.load(open(A/'construction-cameras-public.json'))['views']};train=[59,63,67,73,77,81]
# Conservatively only visible blue cloth; lower tree/traffic occlusions excluded by polygon and color.
polys={59:[[(399,339),(676,306),(681,465),(600,459),(517,463),(455,490),(387,471),(380,354)],[(657,481),(686,475),(692,657),(650,649)]],
63:[[(358,315),(704,289),(715,471),(687,466),(631,449),(559,451),(489,465),(422,471),(335,482),(338,344)],[(697,488),(718,483),(730,701),(693,694)]],
67:[[(343,292),(717,291),(736,468),(663,459),(594,449),(540,454),(488,468),(423,472),(368,482),(341,425)]],
73:[[(367,283),(698,320),(702,392),(654,393),(601,392),(547,391),(499,386),(450,359),(408,345),(368,336)],[(606,401),(652,400),(649,467),(620,481)]],
77:[[(453,289),(666,339),(673,372),(620,360),(577,351),(522,339),(471,322)]],
81:[[(433,291),(493,300),(491,357),(436,384),(423,348)]]}
def project(row,X):
 q=cams[row];C=np.array(q['C']);f=np.array(q['target'])-C;f/=np.linalg.norm(f);r=np.cross(f,[0,1,0]);r/=np.linalg.norm(r);u=np.cross(r,f);d=X-C;z=d@f;return np.stack([(q['W']-1)/2+q['F']*(d@r)/z,(q['H']-1)/2-q['F']*(d@u)/z],-1),z,C
a,b=P['clothFrontLeft'][[0,2]],P['clothFrontRight'][[0,2]];L=np.linalg.norm(b-a);t=(b-a)/L;n=np.array([-t[1],t[0]])
height=900;width=round(height*L/(27.6+5.58));U,Y=np.meshgrid((np.arange(width)+.5)/width,27.6-(np.arange(height)+.5)/height*(27.6+5.58));X=np.stack([a[0]+(b[0]-a[0])*U,Y,a[1]+(b[1]-a[1])*U],-1)
raw=[];valid=[]
for i in train:
 im=np.asarray(Image.open(A/f'{i}-source-private.png').convert('RGB'),np.float32)/255;m=Image.new('L',(im.shape[1],im.shape[0]));d=ImageDraw.Draw(m)
 for q in polys[i]:d.polygon(q,fill=255)
 R,G,B=im.transpose(2,0,1);lum=im.mean(2);sel=(np.asarray(m)>0)&(B>R+.025)&(B>G-.010)&(G>R-.025)&(lum>.24)&(lum<.85)&(B-R<.27);sel=binary_erosion(sel,iterations=2)
 xy,z,C=project(i,X);xx,yy=xy.transpose(2,0,1);v=C-X;cos=(v[...,0]*n[0]+v[...,2]*n[1])/np.linalg.norm(v,axis=-1)
 mask=(z>5)&(xx>2)&(xx<im.shape[1]-3)&(yy>2)&(yy<im.shape[0]-3)&(cos>.20)&(Y<27.3)
 mask&=map_coordinates(sel.astype(np.float32),(yy,xx),order=0,mode='constant',cval=0)>.5
 raw.append(np.stack([map_coordinates(im[:,:,k],(yy,xx),order=1,mode='nearest')for k in range(3)],-1));valid.append(mask)
raw=np.array(raw);valid=np.array(valid)
with warnings.catch_warnings():
 warnings.simplefilter('ignore');med=np.nanmedian(np.where(valid[...,None],raw,np.nan),axis=0)
med=np.nan_to_num(med);agree=valid&(np.max(abs(raw-med[None]),axis=-1)<.085)
support=np.zeros((height,width),bool)
for j,i in enumerate(train):
 for k,r in enumerate(train[j+1:],j+1):
  if np.linalg.norm(np.array(cams[i]['C'])[[0,2]]-np.array(cams[r]['C'])[[0,2]])>=8:support|=agree[j]&agree[k]
base=np.median(med[support],axis=0);# normalize sRGB appearance variation to physically shaded cloth albedo
col=np.clip(med/np.maximum(base,.1)*np.array([.53,.60,.69]),0,1);alpha=gaussian_filter(binary_erosion(support,iterations=1).astype(float),1.0);alpha=np.clip(alpha,0,.94)
Image.fromarray(np.uint8(np.round(np.concatenate((col,alpha[...,None]),axis=2)*255)),'RGBA').save(O/'front-cloth-reflectance-private.png')
rep={'limits':'Conservative manually visible cloth polygons, color gates and two agreeing cameras with ≥8m separation. Source-relative albedo estimate, no emission. Untested as render. Only front plane, no heldout colors; lower fabric obscured by foliage.','trainingRows':train,'atlasWH':[width,height],'multiviewSupported':int(support.sum()),'atlasTotal':int(width*height),'sourceMedianRGB':base.tolist(),'frontXZ':[a.tolist(),b.tolist()],'heightRange':[-5.58,27.6]}
(O/'cloth-reflectance-public.json').write_text(json.dumps(rep,indent=2));print(rep)
