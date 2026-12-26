"""Compare physical output with a 2025 public source photo not used for
baseline training. Camera geometry comes from 1165 reserved controls.
Source 19mm radial fit maps observed pixels to render sensor."""
import cv2,numpy as np,json,sys
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('quality-pilot-387');d=p/'customs-cc0-night-1165';data=d/'actual';Q=json.load(open(d/'registration-1165-private.json'));img=np.asarray(Image.open(p/'north-night-context-1158/context-original-09.jpg').convert('RGB').resize((1500,1000)),dtype='u1');W,H=768,512
yy,xx=np.mgrid[:H,:W];f=Q['K'][0][0];u=(xx+.5)*1500/W-.5;v=(yy+.5)*1000/H-.5;x=(u-750)/f;y=(v-500)/f;rad=1+Q['radialK1']*(x*x+y*y);mx=(x*rad*f+750).astype('f4');my=(y*rad*f+500).astype('f4');ref=cv2.remap(img,mx,my,cv2.INTER_LINEAR)
poly={'clockFaces':[(502,305),(543,290),(605,310),(603,376),(542,359),(495,373)],
'eastBody':[(337,600),(564,550),(556,709),(330,722)],
'northUpperBody':[(571,554),(698,579),(695,659),(570,702)],
'upperStone':[(443,467),(574,434),(696,490),(704,540),(579,513),(438,551)],
'HSBCdome':[(222,561),(269,527),(301,549),(317,598),(302,621),(192,626),(200,594)]}
masks={}
for k,c in poly.items():
 m=np.zeros((1000,1500),'u1');cv2.fillPoly(m,[np.array(c,'i4')],255);m=cv2.remap(m,mx,my,cv2.INTER_NEAREST)>0;masks[k]=m
variants=sys.argv[1:] or ['base'];proof=Image.new('RGB',(W*(len(variants)+1),H+26),'#222');dr=ImageDraw.Draw(proof);proof.paste(Image.fromarray(ref),(0,0));dr.text((4,H+4),'2025 CC0 photograph (undistorted)',fill='white');rows=[]
for i,v in enumerate(variants):
 a=np.asarray(Image.open(data/v/'reserve-oidn.png').convert('RGB'),dtype='f4')/255;b=ref.astype('f4')/255;row={'variant':v,'regions':{}}
 for k,m in masks.items():
  ar=a[m];br=b[m];ma=float(np.mean(np.abs(ar-br)));# exposure-normalized diagnostic only
  gain=np.clip(np.median(br,axis=0)/np.maximum(np.median(ar,axis=0),.02),.25,4.);norm=float(np.mean(np.abs(np.clip(ar*gain,0,1)-br)))
  row['regions'][k]={'pixels':int(m.sum()),'rgbError':ma,'perChannelMedianGainToPhoto':gain.tolist(),'exposureNormalizedError':norm}
 rows.append(row);proof.paste(Image.fromarray((a*255+.5).astype('u1')),((i+1)*W,0));dr.text(((i+1)*W+5,H+4),v+' actual physical render',fill='white')
proof.save(d/'comparison-1166-private.jpg',quality=95);rep={'rows':rows,'limits':'Manual region masks in public reference, mapped with calibrated radial lens correction. Source exposure/lighting and foliage can differ; no exact photometric accuracy claim. This photo is a whole-photo appearance reserve only while not used for material training.'};(d/'evaluation-1166-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
