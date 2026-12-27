"""Fixed native crop and projected physical quad region comparison,
not candidate-dependent masks or a claim of exact camera poses."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');rows=json.load(open(O/'hotel-wall-reserve-camera-private.json'));plan=json.load(open(O/'hotel-native-wall-render-public.json'));faces={p.name.split('hotel-wall-')[1].split('-visibility')[0]:np.load(p)['vertices']for p in O.glob('hotel-wall-*-visibility-private.npz')};out=[];canvas=Image.new('RGB',(1200,900),(18,18,19));d=ImageDraw.Draw(canvas)
for j,i in enumerate([64,66,85]):
 q=rows[str(i)];C=np.array(q['centerMap']);A=np.array(q['frame']);K=np.array(q['K']);rect=next(x['crop']for x in plan['views']if x['wholePhotoReserve']==i)
 src=Image.open(O/q['sourceFile']).convert('RGB').crop(rect);a=Image.open(O/f'hotel-native-wall-reserve{i}-prior-private.png').convert('RGB');b=Image.open(O/f'hotel-native-wall-reserve{i}-multi-private.png').convert('RGB');c=Image.open(O/f'hotel-native-wall-reserve{i}-coherent-private.png').convert('RGB');s0=np.asarray(src.resize(a.size),float);aa=np.asarray(a,float);bb=np.asarray(b.resize(a.size),float);cc=np.asarray(c.resize(a.size),float);mask=np.zeros(aa.shape[:2],np.uint8)
 for v in faces.values():
  co=(v-C)@A.T;uv=(co[:,:2]/co[:,2,None]*K[0,0]+K[:2,2]-np.array(rect[:2]));uv*=np.array([a.width/src.width,a.height/src.height]);cv2.fillPoly(mask,[np.int32(np.rint(uv))],1)
 m=mask.astype(bool);e=[float(np.abs(x-s0).mean())for x in [aa,bb,cc]];m0=[float(np.abs(x-s0)[m].mean())for x in [aa,bb,cc]]
 out.append({'reserveRow':i,'wholeCropMAE255':e,'fixedPhysicalQuadMaskMAE255':m0,'maskPixels':int(m.sum())})
 for k,im0 in enumerate([src,a,b,c]):
  im=im0.copy();im.thumbnail((285,260));canvas.paste(im,(300*k+(300-im.width)//2,300*j+28));d.text((300*k+10,300*j+8),['Actual reserved source','Previous packed atlas','Multi-view chosen','Coherent anchor'][k],fill='white')
canvas.save(O/'hotel-native-wall-reserve-proof-private.jpg',quality=94);(O/'hotel-native-wall-evaluation-public.json').write_text(json.dumps({'limits':'Actual unchanged reserved-photo camera pose and fixed projected physical wall mask. Border rounding resampled conservatively. Does not imply measured geometry improvement.','variants':['prior','multi','coherent'],'rows':out},indent=2));print(out)
