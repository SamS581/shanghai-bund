"""Native original TRAIN day tower masks from the three newly calibrated
south-facing views. Crop true pixels, no generated textures. Tight body
and finance crown polygons exclude adjacent buildings, flags, foreground
and sky. Withheld south photograph used only for fixed evaluation masks
and geometric camera registration, not texture or color fitting."""
from pathlib import Path
import json,numpy as np,cv2
from PIL import Image,ImageDraw
from scipy.optimize import least_squares
p=Path('quality-pilot-387');d=p/'north-context-1016/active-day-1104/day-coverage-1342/promenade-original-1348';o=d/'native-towers-1363';o.mkdir(exist_ok=True)
J=json.load(open(d/'south-registration-1358/poses-1358-private.json'));F=json.load(open(d/'south-registration-1358/registration-1358-public.json'))['sharedFittedFocalNormalized'];S=json.load(open(d/'manifest-original-1348-private.json'));assert all(q['qualifiedCandidate'] for q in J.values());cv2.setNumThreads(2)
POL={
 0:{'finance':[(316,219),(318,210),(324,200),(330,209),(333,221),(333,262),(314,262)],'bund':[(621,159),(631,156),(651,155),(652,172),(669,175),(670,194),(617,200),(616,178),(620,168)]},
 1:{'finance':[(331,217),(332,210),(339,196),(346,210),(349,219),(349,256),(329,257)],'bund':[(645,133),(655,129),(678,128),(682,145),(699,148),(700,172),(642,181),(641,158),(645,145)]},
 3:{'finance':[(361,222),(363,212),(369,202),(376,213),(379,224),(379,263),(359,263)],'bund':[(706,126),(718,121),(744,119),(750,139),(766,145),(767,163),(700,181),(699,155),(704,141)]}}
rows=[];proof=Image.new('RGB',(1200,540),'#222');dr=ImageDraw.Draw(proof)
for j,(k,q) in enumerate(sorted(J.items(),key=lambda x:int(x[0]))):
 i=int(k);r=next(x for x in S if x['id']==q['id']);assert r['role']=='train-candidate';im=Image.open(d/r['file']).convert('RGB');w,h=im.size;assert (w,h)==(4032,3024)
 for n,poly in POL[i].items():
  m=Image.new('L',(w,h));g=ImageDraw.Draw(m);g.polygon([(x*w/768,y*h/576) for x,y in poly],fill=255)
  a=np.array(m);a=cv2.erode(a,np.ones((9,9),'u1'));yy,xx=np.where(a>0);assert len(xx)>300;box=[max(0,int(xx.min())-8),max(0,int(yy.min())-8),min(w,int(xx.max())+9),min(h,int(yy.max())+9)]
  rgba=im.crop(tuple(box));rgba.putalpha(Image.fromarray(a).crop(tuple(box)));fn=f'{n}-train-{i}-1363-rgba.png';rgba.save(o/fn)
  rows.append({'sourceIndex':i,'tower':n,'file':fn,'fullSize':[w,h],'cropNativePx':box,'maskNativePixels':int((a>0).sum()),'cameraWorldM':q['C'],'rotationWorldToCamera':q['R'],'intrinsicsNormalized':q['Knormalized'],'radial':q['radial']})
  rgba.thumbnail((400,240));x=j*400;y=0 if n=='finance' else 270;proof.paste(rgba,(x,y),rgba);dr.text((x+3,y+242),f'TRAIN {i} {n} actual source crop',fill='white')
proof.save(o/'native-crops-1363-private.jpg',quality=94);(o/'sources-1363-private.json').write_text(json.dumps(rows,indent=2))
# Geometry-only registration of the wholly withheld south appearance
# photo through same physical controls and train-only shared focal.
src=(p/'register_new_south_day_lamps_1357.py').read_text();exec(src[:src.index('for first,second in')].replace("o=d/'south-registration-1357'","o=d/'native-towers-1363'"))
q=next(x for x in json.load(open(d/'manifest-original-1348-private.json')) if x['sequence'].startswith('16dc') and x['role']=='appearance-reserve');assert q['sourceIndex']==2
P1,B1=lamp(22);P2,B2=lamp(21);pts=np.array([P1,B1,P2,F if isinstance(F,np.ndarray) else np.r_[fin['crownCenterXZ'][0],fin['bulbY'],fin['crownCenterXZ'][1]],B]);# F from reused landmark script
f=float(json.load(open(d/'south-registration-1358/registration-1358-public.json'))['sharedFittedFocalNormalized']);k1,k2=q['metadata']['camera_parameters'][1:];K=[f*768,f*768,384,288,k1,k2];xz=c0+(np.asarray(q['metadata']['computed_geometry']['coordinates'])-origin)*[95100.,-111100.];target=np.array([[260,160],[268,302],[336,230],[365.7,194.8],[725,91]]);res=np.array([fin['frontLeftWorldM'],fin['frontRightWorldM']]);resUV=np.array([[354.4,219.5],[377.0,220.3]])
def residual(a):
 P,z=project(pts,a,K);return np.r_[((P-target)/np.array([2,2,3,2.5,4])[:,None]).ravel(),np.maximum(0,.5-z)*30,(a[[0,2]]-xz)/2.5,(a[1]-ground(a[0],a[2])-1.5)/.3,a[5]/4]
start=[xz[0]+1.5,ground(*xz)+1.5,xz[1],180,-3,0];lo=[xz[0]-8,ground(*xz)+.75,xz[1]-8,150,-15,-8];hi=[xz[0]+8,ground(*xz)+2.4,xz[1]+8,205,14,8];a=least_squares(residual,start,bounds=(lo,hi),loss='soft_l1',f_scale=2.,max_nfev=200).x;P,z=project(pts,a,K);resP,_=project(res,a,K);err=np.linalg.norm(P-target,axis=1);rv=np.linalg.norm(resP-resUV,axis=1);qual=bool(np.median(err)<4 and max(err)<10 and np.median(rv)<9 and (z>0).all())
# Reserve reference and geometry masks are undistorted to pinhole so the
# actual Blender render is compared at the same optical projection.
ref=np.asarray(Image.open(d/q['file']).convert('RGB').resize((1024,768),Image.Resampling.LANCZOS));mat=np.array([[f*1024,0,512],[0,f*1024,384],[0,0,1.]]);dist=np.array([k1,k2,0.,0.,0.]);maps=cv2.initUndistortRectifyMap(mat,dist,None,mat,(1024,768),cv2.CV_32FC1);ref=cv2.remap(ref,*maps,cv2.INTER_LINEAR);Image.fromarray(ref).save(o/'south-held-02-ref-private.png')
masks={}
for n,poly in {'finance':[(355,219),(358,208),(365,195),(374,210),(377,220),(377,264),(353,264)],'bund':[(696,108),(704,97),(724,88),(744,92),(758,108),(760,158),(698,175),(693,143)]}.items():
 m=Image.new('L',(1024,768));dr=ImageDraw.Draw(m);dr.polygon([(x*1024/768,y*768/576) for x,y in poly],fill=255);a0=cv2.remap(np.asarray(m),*maps,cv2.INTER_NEAREST);Image.fromarray(a0).save(o/(f'south-held-02-{n}-mask.png'));masks[n]=int((a0>0).sum())
pose={'sourceIndex':2,'id':q['id'],'cameraWorldM':a[:3].tolist(),'rotationWorldToCamera':R(a[3:]).tolist(),'intrinsicsNormalized':[f,f*1024/768,.5,.5],'controlMedianPx768':float(np.median(err)),'controlMaxPx768':float(max(err)),'independentFinanceParapetPx768':rv.tolist(),'qualifiedGeometryOnly':qual,'appearanceReserve':True,'fixedEvaluationMaskPixels':masks}
(o/'south-held-02-pose-1363-private.json').write_text(json.dumps(pose,indent=2));rep={'trainingTextureRows':[{'tower':r['tower'],'sourceIndex':r['sourceIndex'],'nativeMaskPixels':r['maskNativePixels']} for r in json.load(open(o/'sources-1363-private.json'))],'reservedPhotoGeometry':{k:v for k,v in pose.items() if k not in ('id','cameraWorldM','rotationWorldToCamera')},'limits':'Three source train crops; one independent appearance reserve used exclusively for physical landmark geometric registration and fixed evaluation regions. No appearance optimization on reserve.'};(o/'prepare-1363-public.json').write_text(json.dumps(rep,indent=2));print(rep,flush=True)
