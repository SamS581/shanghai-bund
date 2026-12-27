"""Audit actual day/night training camera projection of the two selected
dusk tower geometries before attempting mode-specific facade transfer."""
import cv2,numpy as np,json
from pathlib import Path
from PIL import Image,ImageDraw
O=Path('quality-pilot-387/journey-expansion-1493/signal-east-multiview-1958');cams=json.load(open(O/'east-mode-corrected-cameras-private.json'))
tower=np.load(O/'east-shanghai-tower-refined-geometry-private.npz')['points'].reshape(-1,3);swfc=np.load(O/'east-swfc-refined-geometry-private.npz')['points']
items=[];report=[]
for name in ['day-2-color','commons165','owner-night-00','owner-night-02','owner-night-04','owner-night-05','owner-night-06']:
 q=cams[name];folder=O/f"mode-{q['mode']}-sources-private";raw=cv2.imread(str(folder/q['color']),cv2.IMREAD_UNCHANGED);im=raw[:,:,:3].copy();W,H=im.shape[1],im.shape[0];K=np.array(q['K']);A=np.array(q['frameMap']);C=np.array(q['originMap']);bounds=[]
 for label,P,col in [('Shanghai Tower',tower,(0,255,0)),('SWFC',swfc,(255,255,0))]:
  z=(P-C)@A.T;good=z[:,2]>10;p=z[good,:2]/z[good,2,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]];ifVisible=np.mean((p[:,0]>0)&(p[:,0]<W)&(p[:,1]>0)&(p[:,1]<H))
  hull=cv2.convexHull(np.int32(np.rint(p)));cv2.polylines(im,[hull],True,col,3);bounds.append([*p.min(0),*p.max(0)]);report.append({'source':name,'landmark':label,'projectedVisibleFraction':float(ifVisible),'nativeBounds':bounds[-1]})
 if len(bounds)==2:
  b=np.array(bounds);lo=np.maximum(np.floor(b[:,:2].min(0)-35).astype(int),0);hi=np.minimum(np.ceil(b[:,2:].max(0)+35).astype(int),[W,H]);x,y=lo;X,Y=hi
  if X>x and Y>y:
   tile=Image.fromarray(im[y:Y,x:X,::-1]);tile.thumbnail((320,235));panel=Image.new('RGB',(350,263),'white');ImageDraw.Draw(panel).text((4,4),name,fill='black');panel.paste(tile,((350-tile.width)//2,22));items.append(panel)
out=Image.new('RGB',(700,263*((len(items)+1)//2)),'white')
for k,i in enumerate(items):out.paste(i,((k%2)*350,(k//2)*263))
out.save(O/'east-two-towers-mode-registration-overlay-private.jpg',quality=93)
(O/'east-two-towers-mode-registration-public.json').write_text(json.dumps({'limits':'Training anchor images and selected physical dusk geometry projected using prior mode camera calibration; no mode selection or photo comparison yet. Green Shanghai Tower, cyan WFC.','results':report},indent=2));print(report)
