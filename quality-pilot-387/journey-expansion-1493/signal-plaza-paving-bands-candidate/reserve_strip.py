from sweep_surface import *
poses=json.load(open(J/'camera-registration-1505/journey-registered-poses-1505-private.json'))
Q=np.array(r['cornersNearFarLandwardRiverwardXYZ'])
def crop(c,rot,id,tar,F):
 f,rr,u=basis(c,tar);xx,yy=np.meshgrid(np.arange(W)+.5-W/2,H/2-(np.arange(H)+.5));ray=f+xx[:,:,None]/F*rr+yy[:,:,None]/F*u;ray=ray@rot;ray/=np.linalg.norm(ray,axis=-1,keepdims=True)
 with Image.open(files[id])as im:
  im.draft('RGB',(3840,1920));im=np.array(im.convert('RGB'))
 h,w=im.shape[:2];mx=(np.arctan2(ray[...,0],-ray[...,2])%(2*np.pi)/(2*np.pi)*w-.5);my=((.5-np.arcsin(ray[...,1])/np.pi)*h-.5)
 return Image.fromarray(np.stack([map_coordinates(im[...,i],[my,mx],order=1,mode='wrap')for i in range(3)],-1))
for i in [77,82,87,92,97,102,107]:
 p=poses[i];c=np.array(p['candidateCameraLocalM']);rot=np.array(p['rotationCameraToWorld'])
 for k,tar,F in [('b',BT,BF),('p',PT,PF)]:
  im=crop(c,rot,p['id'],tar,F);im.save(O/f'reserve-{i}-{k}-private.jpg',quality=91)
  dr=ImageDraw.Draw(im);f,_,_=basis(c,tar)
  for a,b in [(0,1),(0,2),(1,3),(2,3)]:
   pa,pb=Q[a].copy(),Q[b].copy();za=(pa-c)@f;zb=(pb-c)@f
   if za<=.15 and zb<=.15:continue
   if za<=.15:pa=pa+(pb-pa)*(.15-za)/(zb-za)
   if zb<=.15:pb=pb+(pa-pb)*(.15-zb)/(za-zb)
   pp=projection(c,np.array([pa,pb]),tar,F);dr.line([tuple(z)for z in pp],fill='lime',width=2)
  for j,q in enumerate(Q):
   if (q-c)@f<.15:continue
   xx,yy=projection(c,q,tar,F)
   if -20<xx<1100 and -20<yy<740:dr.ellipse((xx-4,yy-4,xx+4,yy+4),outline='yellow',width=2);dr.text((xx+6,yy),str(j),fill='yellow')
  dr.text((15,10),f'whole reserve {i} {k}',fill='white');im.save(O/f'reserve-overlay-{i}-{k}-private.jpg',quality=91)
