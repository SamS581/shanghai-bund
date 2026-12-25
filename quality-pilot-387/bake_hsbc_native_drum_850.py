"""Native local daylight atlas for actual measured octagonal drum and
previously warped lower window pedestal. Source photos registered against
measured landmarks; manual visible corner quads give correct local
texture correspondence where global pinhole pose is imperfect.
2025 oblique photo remains untouched and excluded."""
import numpy as np,json
from PIL import Image,ImageDraw
from pathlib import Path
from scipy.ndimage import map_coordinates
p=Path('quality-pilot-387');d=p/'hsbc-native-day-838';out=p/'hsbc-native-drum-850';out.mkdir(exist_ok=True)
# T0 -> T1 etc in existing measured geometry. Coordinates on 1500px
# observations, source-visible cornice/pilaster centers. Central face7
# is east-facing; 0 and 6 are the narrow south/north diagonal faces.
srcs={
 '2025':{'name':'HSBC Building, Shanghai 20250501-1.jpg','license':'CC0 1.0','credit':'Suicasmo','top':{0:[689,232],1:[629,266],6:[910,245],7:[806,220]},'bottom':{0:[686,291],1:[625,306],6:[910,310],7:[806,282]},'lower':[[823,293],[678,308],[669,401],[823,392]]},
 '2021':{'name':'上海外滩汇丰银行大楼2021.jpg','license':'CC BY-SA 4.0','credit':'ScareCriterion12','top':{0:[710,330],1:[661,353],6:[836,350],7:[785,328]},'bottom':{0:[708,373],1:[660,391],6:[836,393],7:[786,371]},'lower':[[795,383],[704,383],[703,436],[797,434]]}
}
def homography(a,b):
 rows=[]
 for (x,y),(u,v) in zip(a,b):
  rows += [[x,y,1,0,0,0,-u*x,-u*y,-u],[0,0,0,x,y,1,-v*x,-v*y,-v]]
 _,_,vh=np.linalg.svd(rows);H=vh[-1].reshape(3,3);return H/H[2,2]
def rectify(src,quad,W,H):
 im=np.asarray(Image.open(d/src).convert('RGB'));scale=im.shape[1]/1500
 yy,xx=np.mgrid[:H,:W];u=(xx+.5)/W;v=(yy+.5)/H
 Hm=homography([[0,0],[1,0],[1,1],[0,1]],np.asarray(quad))
 X=np.stack((u,v,np.ones_like(u)),-1)@Hm.T;uv=X[...,:2]/X[...,2:]*scale
 a=np.stack([map_coordinates(im[...,i],[uv[...,1],uv[...,0]],order=1,mode='constant',cval=0) for i in range(3)],-1)
 mask=((uv[...,0]>=0)&(uv[...,0]<im.shape[1]-1)&(uv[...,1]>=0)&(uv[...,1]<im.shape[0]-1))
 # No sky or outside known source face; conservative feather at exact face boundary.
 edge=np.minimum.reduce([u,1-u,v,1-v]);alpha=np.clip(edge/.018,0,1)*mask
 return a,alpha
def quad(s,i):
 j=(i+1)%8;return [s['top'][i],s['top'][j],s['bottom'][j],s['bottom'][i]]
rows=[]
for face in [0,6,7,'lower']:
 W,H=(640,360) if face==7 else ((768,480) if face=='lower' else (384,360))
 q={k:(v['lower'] if face=='lower' else quad(v,face)) for k,v in srcs.items()}
 cols={k:rectify(v['name'],q[k],W,H) for k,v in srcs.items()}
 A,M=cols['2025'];B,N=cols['2021'];common=(M>.9)&(N>.9);normGood=common&(A.min(-1)>65)&(B.min(-1)>65)&((A.max(-1)-A.min(-1))<80)&((B.max(-1)-B.min(-1))<80)
 gain=np.clip(np.median(A[normGood],axis=0)/np.median(B[normGood],axis=0),.7,1.3);B=np.clip(B*gain,0,255)
 mae=float(np.abs(A.astype('f4')-B.astype('f4'))[common].mean()/255)
 # Use single close source, without averaging misregistered original
 # geometries/shadows. Second independently rectified view checks overall color.
 rgba=np.dstack((A.astype('u1'),np.uint8(M*255)));Image.fromarray(rgba).save(out/f'face-{face}-2025-day.png')
 Image.fromarray(np.dstack((B.astype('u1'),np.uint8(N*255)))).save(out/f'face-{face}-2021-check.png')
 rows.append({'face':face,'resolution':[W,H],'sourceUVsAt1500px':q,'supportTexels':int((M>.1).sum()),'independentlyRectifiedOverlap':int(common.sum()),'sourceOverlapColorMAEAfterRobustBalance':mae,'source2021Gain':gain.tolist()})
rep={'rows':rows,'limits':'Local wall face photo coordinates aligned by authored observation, no full 3D scan. The two views differ in lighting, angle and projection; overlap color MAE is not holdout renderer error. Close Suicasmo 2025 CC0 selected; 2021 check CC BY-SA 4.0; no oblique holdout color used.'};(out/'bake-public.json').write_text(json.dumps(rep,indent=2));print(json.dumps(rep,indent=2))
panel=Image.new('RGB',(1000,900),(26,26,26));draw=ImageDraw.Draw(panel)
for i,face in enumerate([0,6,7,'lower']):
 for j,k in enumerate(['2025-day','2021-check']):
  im=Image.open(out/f'face-{face}-{k}.png');im.thumbnail((480,190));x=j*500;y=i*225;panel.paste(im,(x+10,y+25),im);draw.text((x+10,y+7),f'Face {face} | {k}',fill='white')
panel.save(out/'atlas-comparison.jpg',quality=93)
