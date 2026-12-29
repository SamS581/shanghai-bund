"""Score multiview shade candidates by source-visible bright component
physical size. Reject distant light alias matches before manual visual
selection. Pixel marks and results remain private inputs."""
import numpy as np,json
from scipy.ndimage import label,center_of_mass,find_objects
from scipy.spatial import cKDTree
from pathlib import Path
from PIL import Image,ImageDraw
R=Path('quality-pilot-387/journey-expansion-1493/signal-near-rail-1967');D=json.load(open(R/'original-corridor-fourth-pier-shade-candidates-private.json'));C={q['row']:q for q in json.load(open(R/'original-corridor-fourth-rail-reference-cameras-private.json'))};B=np.array([[1,0,0],[0,0,-1],[0,1,0]]);imdata={}
for i,q in C.items():
 im=Image.open(R/f'original-corridor-fourth-rail-{i}-train-source-private.jpg').convert('RGB');a=np.array(im,float)/255;y,x=np.indices(a.shape[:2]);m=(a[:,:,0]>.87)&(a[:,:,1]>.78)&(a[:,:,0]-a[:,:,2]>.055)&(y>40)&(y<200);L,n=label(m);cnt=np.bincount(L.ravel());good=np.flatnonzero((cnt>=3)&(cnt<=2500));good=good[good!=0];boxes=find_objects(L);points=np.array(center_of_mass(m,L,good))[:,::-1];sz=np.array([[boxes[k-1][1].stop-boxes[k-1][1].start,boxes[k-1][0].stop-boxes[k-1][0].start]for k in good]);imdata[i]=(im,points,cKDTree(points),sz)
out=[]
for j,d in enumerate(D):
 q=d['shade'];p=B.T@np.array(q['world']);dims=[]
 for i,px in zip(q['rows'],q['trainingPx']):
  cam=C[i];z=np.dot(np.asarray(cam['cameraFrame'])[2],p-np.asarray(cam['cameraLocalM']));im,X,kd,sz=imdata[i];err,k=kd.query(px)
  if err>2 or z<0:continue
  # The bright elliptical core is smaller than the complete glass shade;
  # physical bounds permissive but far-city point sources are excluded.
  wh=sz[k]*z/cam['focalPx'];dims.append((i,px,z,wh.tolist()))
 ok=[x for x in dims if .07<=x[3][0]<=.60 and .16<=x[3][1]<=.95 and x[3][1]>x[3][0]*1.05]
 if len(ok)<3 or len(q['rows'])<3 or q['railOffsetM']>2.6:continue
 out.append(dict(index=j,station=q['station'],railOffsetM=q['railOffsetM'],qualifiedSizeViews=len(ok),allViews=len(q['rows']),medianHeightM=float(np.median([x[3][1]for x in ok])),medianWidthM=float(np.median([x[3][0]for x in ok])),medianPx=q['medianPx'],leaveOneMedianPx=q['leaveOneMedianPx'],view=min(ok,key=lambda x:x[2])))
out=sorted(out,key=lambda a:(-a['qualifiedSizeViews'],-a['allViews'],a['medianPx']));print('physically plausible shade candidates',len(out),[(x['index'],round(x['station'],1),x['qualifiedSizeViews'],round(x['medianHeightM'],2),round(x['railOffsetM'],2))for x in out])
(R/'original-corridor-fourth-pier-size-review-private.json').write_text(json.dumps(out,indent=2))
sheet=Image.new('RGB',(960,max(120,120*((len(out)+5)//6))),'#222');d=ImageDraw.Draw(sheet)
for j,q in enumerate(out):
 i,px,z,wh=q['view'];im=imdata[i][0];x,y=map(int,map(round,px));im=im.crop((x-25,y-24,x+25,y+46)).resize((110,100));a=j%6*160;b=j//6*120;sheet.paste(im,(a,b+17));d.text((a+2,b+2),f"{q['index']} s{q['station']:.1f} v{q['qualifiedSizeViews']}",fill='white')
sheet.save(R/'original-corridor-fourth-pier-size-review-private.jpg',quality=94)
