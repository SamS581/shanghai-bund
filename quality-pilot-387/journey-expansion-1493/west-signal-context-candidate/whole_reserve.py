import crop_context as cc
from crop_context import *
allpose=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
from PIL import Image,ImageDraw
for name,tar,f,points,idx in [
('kaishi',[110,18,548],800,json.load(open(O/'landmarks-private.json'))['fits'],[2,92,97,102,107,112]),
('bright',[162,49,622],500,json.load(open(O/'bright-landmarks-private.json'))['fits'],[2,7,17,102,107,112])]:
 cc.F=f
 keys=['dome_cap_apex','dome_eave_center','wing_left_corner_cornice'] if name=='kaishi' else ['antenna_tip','crown_peak','main_east_corner_at_top','main_right_corner_at_top','main_left_stepped_corner']
 result={};mont=Image.new('RGB',(1080*3,720*2))
 for k,i in enumerate(idx):
  p=allpose[i];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);r=np.array(p['rotationCameraToWorld'])
  im=crop(c,r,p['id'],tar);im.save(O/f'{name}-whole-{i}-private.jpg',quality=91)
  dr=ImageDraw.Draw(im);rows={}
  for j,key in enumerate(keys):
   q=project(c,np.array(points[key]['xyz']),tar);x,y=q
   dr.ellipse((x-6,y-6,x+6,y+6),outline=['lime','cyan','yellow','magenta','orange'][j],width=2)
   dr.text((x+6,y+6),str(j),fill='white');rows[key]=q.tolist()
  dr.text((8,8),f'Whole photo reserve {i}',fill='white')
  im.save(O/f'{name}-whole-overlay-{i}-private.jpg',quality=92);mont.paste(im,((k%3)*1080,(k//3)*720));result[i]=rows
 mont.resize((2160,960)).save(O/f'{name}-whole-contact-private.jpg',quality=91);(O/f'{name}-whole-projections-private.json').write_text(json.dumps(result,indent=2))
