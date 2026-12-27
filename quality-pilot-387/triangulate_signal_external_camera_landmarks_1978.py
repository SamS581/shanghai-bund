"""Native dusk architectural control tracks independent of the two target
towers, for eventual pose-only calibration of day/night evaluation photos."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
J=Path('quality-pilot-387/journey-expansion-1493');O=J/'signal-east-multiview-1958';C=np.load(J/'west-full-feature-refine-1559/west-full-corrected-1559-private.npz')['C'];A=np.load(O/'east-training-triangulation-private.npz')['A'];K=np.load(O/'east-training-triangulation-private.npz')['K'];F=K[0,0];center=K[:2,2]
rows=[44,65,86];source=[cv2.imread(str(O/f'view{i:02d}-private.jpg'))for i in rows]
# Manually checked native training roof/sphere features. Target tower and
# WFC omitted; broad source template searches on separated training cameras.
marks={
'pearl antenna apex':[(710,443),(596,445),(473,450)],
'pearl upper sphere center':[(710,717),(596,716),(473,728)],
'central gold spire tip':[(1611,656),(1528,659),(1444,675)],
'green roof left':[(1407,785),(1261,787),(1118,794)],
'green roof right':[(1480,782),(1343,787),(1192,794)],
'blue roof ridge':[(1293,737),(1180,736),(1056,744)],
'near left lantern dome apex':[(860,902),(713,904),(556,914)],
'second dome apex':[(979,870),(890,879),(791,886)]}
out=[];report=[];annotated=[]
for label,guesses in marks.items():
 x,y=guesses[0];r=13;template=cv2.getRectSubPix(source[0],(2*r+1,2*r+1),(float(x),float(y))).astype(np.float32)
 pix=[(float(x),float(y))];scores=[1.]
 for im,(xx,yy) in zip(source[1:],guesses[1:]):
  left=max(r,xx-44-r);top=max(r,yy-30-r);right=min(im.shape[1]-r,xx+44+r+1);bottom=min(im.shape[0]-r,yy+30+r+1);area=im[top:bottom,left:right].astype(np.float32)
  m=cv2.matchTemplate(area,template,cv2.TM_CCOEFF_NORMED);_,a,_,ij=cv2.minMaxLoc(m);i,j=ij;pix.append((left+i+r,top+j+r));scores.append(float(a))
 uv=np.array(pix);rays=(np.c_[(uv-center)/F,np.ones(len(rows))])@A;rays/=np.linalg.norm(rays,axis=1)[:,None];M=np.eye(3)[None]-rays[:,:,None]*rays[:,None,:];P=np.linalg.lstsq(M.sum(0),np.sum(M@C[rows,:,None],axis=0)[:,0],rcond=None)[0]
 z=(P-C[rows])@A.T;pred=z[:,:2]/z[:,2,None]*F+center;err=np.linalg.norm(pred-uv,axis=1);valid=float(err.max())<3.5 and min(scores)>.58 and np.all(z[:,2]>400) and P[1]>20
 rr={'label':label,'sourceRows':rows,'sourcePixelCoordinates':uv.tolist(),'templateScores':scores,'maxReprojectionPixels':float(err.max()),'world':P.tolist(),'accepted':bool(valid)};out.append(rr);print(rr,flush=True)
 # Private matching thumbnail shows selected precise same object features.
 panel=Image.new('RGB',(390,115),'white');dr=ImageDraw.Draw(panel);dr.text((2,1),f'{label} max {err.max():.1f}px',fill='black')
 for j,(im,(xx,yy)) in enumerate(zip(source,uv)):
  crop=cv2.getRectSubPix(im,(55,55),(float(xx),float(yy)));p=Image.fromarray(crop[:,:,::-1]).resize((98,98));d=ImageDraw.Draw(p);d.line((45,49,53,49),fill='red',width=1);d.line((49,45,49,53),fill='red',width=1);panel.paste(p,(j*130+10,16))
 annotated.append(panel)
panel=Image.new('RGB',(390,115*len(annotated)),'white')
for i,p in enumerate(annotated):panel.paste(p,(0,115*i))
panel.save(O/'east-external-actual-control-matches-private.jpg',quality=95)
(O/'east-external-architecture-landmarks-private.json').write_text(json.dumps(out,indent=2));(O/'east-external-architecture-landmarks-public.json').write_text(json.dumps({'limits':'Three actual separated dusk training views; template-linked manually identified external architecture controls only, no mode target photos used. Accepted points meet geometric reprojection and patch similarity constraints; visually review matches.','rows':[{'label':v['label'],'sourceRows':rows,'templateScores':v['templateScores'],'maxReprojectionPixels':v['maxReprojectionPixels'],'accepted':v['accepted']}for v in out]},indent=2))
