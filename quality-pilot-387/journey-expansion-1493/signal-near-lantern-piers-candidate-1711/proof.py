from predictor import *
from fit_pier import points,obs
from PIL import ImageDraw
models=json.load(open(P/'fit-piers-public.json'))
panels=[]
for lab in ('A','B'):
 pp=points(models[lab]['parameters'])
 views=list(dict.fromkeys((i,k)for i,k,j,xy in obs[lab]['train']+obs[lab]['reserve']))
 for i,k in views:
  im=Image.open(P.parent/'signal-night-near-lantern-candidate-1708'/f'{k}-{i}-private.jpg')
  d=ImageDraw.Draw(im)
  xy=np.array([proj(i,k,v) for v in pp])
  for e in [(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]:
   d.line([tuple(xy[l])for l in e],fill='#54ef9f',width=2)
  for s in ('train','reserve'):
   for ii,kk,j,p in obs[lab][s]:
    if (ii,kk)!=(i,k):continue
    d.ellipse([p[0]-4,p[1]-4,p[0]+4,p[1]+4],outline='yellow',width=2)
  bb=(max(0,int(xy[:,0].min()-40)),max(0,int(xy[:,1].min()-40)),min(1000,int(xy[:,0].max()+40)),min(750,int(xy[:,1].max()+40)))
  im=im.crop(bb);im.thumbnail((310,250));panel=Image.new('RGB',(340,285),'#222222');panel.paste(im,((340-im.width)//2,25));d=ImageDraw.Draw(panel);d.text((6,5),f'{lab} {i} {k} '+('RESERVE'if any((ii,kk)==(i,k)for ii,kk,j,p in obs[lab]['reserve'])else'TRAIN'),fill='white');panels.append(panel)
out=Image.new('RGB',(340*3,285*((len(panels)+2)//3)),'#222222')
for j,im in enumerate(panels):out.paste(im,(340*(j%3),285*(j//3)))
out.save(P/'near-pier-projection-proof-private.jpg',quality=93)
