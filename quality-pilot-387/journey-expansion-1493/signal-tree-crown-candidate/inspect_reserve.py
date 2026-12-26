from fit_crown import *
poses=json.load(open(cc.P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
for i in [82,87,92,97]:
 p=poses[i];c=np.array(p['candidateCameraLocalM']);r=np.array(p['rotationCameraToWorld']);im=cc.crop(c,r,p['id'],T);im.save(cc.O/f'crown-reserve-{i}-private.jpg');d=ImageDraw.Draw(im)
 for x in range(0,1080,25):d.line((x,0,x,720),fill=(85,90,85));d.text((x,10),str(x),fill='white')
 for y in range(0,720,25):d.line((0,y,1080,y),fill=(85,90,85));d.text((5,y),str(y),fill='white')
 for y in [-6.293,-4.084,-2,0,1]:
  x,p=cc.project(c,[191,y,547.85],T);d.ellipse((x-4,p-4,x+4,p+4),outline='red',width=2);d.text((x+7,p),str(y),fill='yellow')
 im.save(cc.O/f'crown-reserve-grid-{i}-private.jpg')
