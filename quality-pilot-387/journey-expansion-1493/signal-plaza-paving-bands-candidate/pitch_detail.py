from sweep_surface import *
# Native rectified view under near strip segment; no atlas publication.
for k,region in [('dark',(0.3,5.3,.2,3.3)),('light',(0.3,5.3,-2.0,-.1)),('seat',(0.7,5.5,-5.8,-2.4))]:
 s0,s1,t0,t1=region
 s=np.arange(s0,s1,.01)+.005;t=np.arange(t0,t1,.01)+.005;S,T=np.meshgrid(s,t);st=np.stack([S,T],-1);q=xyz(st)
 for i in [64,65,66]:
  im,m=cam_image(i,native=True)
  n,mm=proj(q,C[i],R[i],*im.shape[:2])
  rgb=np.stack([map_coordinates(im[...,z],[n,mm],order=1,mode='wrap')for z in range(3)],-1)
  Image.fromarray(rgb).save(O/f'pitch-{k}-{i}-private.png')
