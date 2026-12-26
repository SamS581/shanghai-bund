import crop_context as cc
from crop_context import *
from make_planter import target
cc.F=850
rr=json.load(open(O/'bench-regular-fit-private.json'));points={k:np.array(v)for k,v in rr['points'].items()}
allpose=json.load(open(P/'camera-registration-1505/journey-registered-poses-1505-private.json'))
ids=[82,87,92,97]
key=['outer_elbow_top','outer_short_tip_top','inner_short_tip_top','inner_elbow_top','inner_far_end_inferred','outer_far_end_top']
report={}
for i in ids:
 p=allpose[i];assert p['role']=='appearance-reserve';c=np.array(p['candidateCameraLocalM']);r=np.array(p['rotationCameraToWorld'])
 im=crop(c,r,p['id'],target);im.save(O/f'bench-whole-{i}-private.jpg',quality=94);d=ImageDraw.Draw(im)
 q=[tuple(project(c,points[k],target))for k in key];d.line(q+[q[0]],fill='lime',width=2)
 for k,(x,y) in zip(key,q):d.ellipse((x-3,y-3,x+3,y+3),outline='magenta',width=2)
 d.text((8,8),f'Whole photo reserve {i}',fill='white')
 im.save(O/f'bench-whole-overlay-{i}-private.jpg',quality=94)
 report[i]={k:list(v)for k,v in zip(key,q)}
(O/'bench-reserve-projected-private.json').write_text(json.dumps(report,indent=2))
