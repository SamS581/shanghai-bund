"""CPU emulation of night facet sampling at native training source
viewpoints: confirms UV placement before actual WebGL QA, not a final render."""
import json,numpy as np,cv2
from pathlib import Path
from PIL import Image,ImageDraw
m=json.load(open('historic-night-facet-atlas.json'));atlas=np.asarray(Image.open(m['atlasFile']).convert('RGBA'),np.float32)/255;atlas=cv2.GaussianBlur(atlas,(0,0),4.0);west=json.load(open('west-surfaces-strict/west-photo-manifest.json'));S=448
sheet=Image.new('RGB',(S*3,S*3+72),(237,237,237));d=ImageDraw.Draw(sheet)
stats=[]
for j,z0 in enumerate([-120,20,136]):
 q=min(west['sources'],key=lambda a:abs(a['cameraWorldM'][2]-z0));rgba=np.asarray(Image.open('west-surfaces-strict/'+q['colorFile']).convert('RGBA').resize((S,S),Image.Resampling.LANCZOS),np.float32)/255;dmap=np.asarray(Image.open('west-surfaces-v2/'+q['depthFile']).convert('RGBA'));depth=(dmap[:,:,0].astype(float)*256+dmap[:,:,1])/65535*150;f=S*q['intrinsicsNormalized'][0];xx,yy=np.meshgrid(np.arange(S)+.5,np.arange(S)+.5);ray=np.stack([(xx-S/2)/f,(yy-S/2)/f,np.ones_like(xx)],-1)@np.asarray(q['rotationWorldToCamera']);world=ray*depth[...,None]+q['cameraWorldM'];valid=(dmap[:,:,3]>128)&(rgba[:,:,3]>.7)
 rgb=rgba[:,:,:3];lum=rgb@np.array([.299,.587,.114]);ss=lambda a,b,x:np.clip((x-a)/(b-a),0,1)**2*(3-2*np.clip((x-a)/(b-a),0,1))
 preserve=ss(.43,.83,lum)*(.52+.36*ss(.025,.24,rgb[:,:,0]-rgb[:,:,2]));col=rgb*np.array([.25,.25,.29])*(1-preserve[...,None])+rgb*np.array([1,.82,.59])*preserve[...,None];best=np.zeros((S,S));c=col.copy()
 for r in m['rows']:
  rel=world[:,:,[0,2]]-r['frontXZ'];u=.5-(rel@np.array(r['tangentXZ']))/r['widthM'];v=(world[:,:,1]-r['baseY'])/(r['topY']-r['baseY']);dist=np.abs(rel@np.array(r['eastNormalXZ']));rr=r['rect'];uu=(rr[0]+rr[2]*np.clip(u,.007,.993))*atlas.shape[1]-.5;vv=(1-(rr[1]+rr[3]*np.clip(v,.007,.993)))*atlas.shape[0]-.5
  tex=cv2.remap(atlas,uu.astype(np.float32),vv.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT);edge=ss(.015,.08,u)*(1-ss(.92,.985,u))*ss(.015,.08,v)*(1-ss(.92,.985,v));strength=edge*ss(.60,.99,tex[:,:,3])*(1-ss(r['planeToleranceM']*.18,r['planeToleranceM'],dist));strength[~valid]=0;take=strength>best;c[take]=tex[:,:,:3][take]*(.66+.64*lum[take,None]);best[take]=strength[take]
 final=col*(1-.72*best[...,None])+c*.72*best[...,None];stats.append({'sourceId':q['id'],'changedPixels':int((best>.15).sum()),'strongPixels':int((best>.65).sum())})
 for i,(lab,img) in enumerate([('Dusk source',rgb),('Inferred night',col),('Actual atlas on 3D surface',final)]):
  img=np.where(valid[...,None],img,.03);sheet.paste(Image.fromarray(np.uint8(np.clip(img*255,0,255))),(i*S,j*(S+24)));d.text((i*S+4,j*(S+24)+S+2),lab,fill='black')
sheet.save('night-atlas-cpu-preview.jpg',quality=92);json.dump({'views':stats,'limits':'CPU source-camera shader equivalent, not novel-view WebGL.'},open('night-atlas-cpu-preview.json','w'),indent=2);print(stats)
