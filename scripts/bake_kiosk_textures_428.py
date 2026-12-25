"""Native source rectification for observed cart front panels; only static
cart surfaces, no visitor pixels. Actual public Mapillary CC BY-SA4.0."""
import json,numpy as np,cv2
from PIL import Image
from pathlib import Path
p=Path('quality-pilot-387/kiosk-training-427');out=p/'textures-428';out.mkdir(exist_ok=True);key='1720384889483021';s=next(x for x in json.load(open(p/'manifest.json')) if x['key']==key);q=next(x for x in json.load(open('capture/poses.json'))['poses'] if x['id']==key and x['role']=='train')
N=2400;f=s['focal']*3;R=np.array(s['rotationWorldToCamera'],np.float32);Y,X=np.mgrid[:N,:N].astype('f4');ray=np.stack([(X+.5-N/2)/f,(Y+.5-N/2)/f,np.ones_like(X)],-1)@R
r=ray@np.asarray(q['rotationCameraToWorld'],np.float32);norm=np.linalg.norm(r,axis=-1);u=(np.arctan2(r[...,0],-r[...,2])%(2*np.pi))/(2*np.pi);v=.5-np.arcsin(np.clip(r[...,1]/norm,-1,1))/np.pi
I=np.asarray(Image.open('full-originals/'+key+'.jpg').convert('RGB'));rgb=cv2.remap(I,(u*I.shape[1]-.5).astype('f4'),(v*I.shape[0]-.5).astype('f4'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
surfaces=[('blue-display',[[398,374],[465,372],[466,425],[398,429]],(210,165)),('blue-base',[[398,429],[466,425],[463,452],[401,458]],(210,90)),('red-display',[[244,406],[312,397],[321,445],[242,448]],(210,150))]
for name,quad,size in surfaces:
 w,h=size;A=np.float32(quad)*3;B=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]);M=cv2.getPerspectiveTransform(A,B);img=cv2.warpPerspective(rgb,M,(w,h),flags=cv2.INTER_CUBIC);Image.fromarray(img).save(out/(name+'.png'))
# Actual cloth and roof representative color sampled only within known static surfaces.
colors={'redCanopy':np.median(rgb[355*3:375*3,188*3:228*3].reshape(-1,3),axis=0).tolist(),'blueRoof':np.median(rgb[360*3:368*3,415*3:445*3].reshape(-1,3),axis=0).tolist(),'brownBase':np.median(rgb[438*3:447*3,405*3:420*3].reshape(-1,3),axis=0).tolist()}
(out/'report.json').write_text(json.dumps({'source':'andreymaznyak / Mapillary CC BY-SA4.0','sourcePhotoId':key,'surfaces':[{'name':n,'size':sz} for n,_,sz in surfaces],'actualMedianRGB':colors,'limits':'Manual quadrilateral rectification of actual static cart panels. Depth, side/back and illumination inferred; no individual visitor pixels.'},indent=2))
