"""Independent whole-photo corner and luminous-center validation, with
occluded corners deliberately excluded. Prior lamp center comparison
uses the same measured landmark reference, not fitted training pixels."""
import json,numpy as np
from pathlib import Path
from PIL import Image,ImageDraw
root=Path('near-rail-held-344');V=json.load(open(root/'views.json'));M=json.load(open('extended-piers-350/report.json'))['piers'];out=Path('extended-piers-350')
obs={'A':(3,{'TL':[492,409],'TR':[642,402],'BL':[499,493],'BR':[642,489],'mount':[565,393],'shade':[550,70]}),'B':(4,{'TL':[660,367],'TR':[789,360],'BL':[658,445],'mount':[721,351],'shade':[746,70]}),'C':(6,{'TL':[114,638],'TR':[393,591],'BR':[413,711],'mount':[260,590]})}
old=[]
for f in ['mapillary-far-south-lamps','mapillary-next-south-lamps']:old+=json.load(open('bund-progress/data/reconstruction/'+f+'.json'))['fixtures']
rows=[];grid=Image.new('RGB',(1500,325),'#222')
for j,p in enumerate(M):
 tag=p['id'][-1];i,labels=obs[tag];q=V[i]
 def project(P):
  x,y,z=np.array(q['rotationWorldToCamera'])@(np.array(P)-np.array(q['cameraWorldM']));fx,fy,cx,cy=q['intrinsics'];return np.array([x/z*fx+cx,y/z*fy+cy])
 P={**p['frontCorners'],'shade':p['shadeWorldM']};err={k:float(np.linalg.norm(project(P[k])-v)) for k,v in labels.items()}
 oldShade=None
 if 'shade' in labels:oldShade=float(np.linalg.norm(project(min(old,key=lambda q:abs(q['centerWorldM'][2]-p['shadeAnchorZ']))['centerWorldM'])-labels['shade']))
 rows.append({'id':tag,'holdoutZ':q['zM'],'errorsPx':err,'medianErrorPx':float(np.median(list(err.values()))),'priorShadeErrorPx':oldShade})
 im=Image.open(root/f'rail-{i}.jpg');d=ImageDraw.Draw(im);d.line([tuple(project(P[k])) for k in ['TL','TR','BR','BL','TL']],fill='#00ffff',width=3);d.line([tuple(project(P[k])) for k in ['mount','shade']],fill='#00ff66',width=3)
 for k,(u,v) in labels.items():d.ellipse((u-5,v-5,u+5,v+5),outline='#ffff00',width=3)
 im.thumbnail((500,304));grid.paste(im,(j*500,0));ImageDraw.Draw(grid).text((j*500+3,304),f'Withheld {tag} z {q["zM"]:.1f}m; median {rows[-1]["medianErrorPx"]:.1f}px',fill='white')
grid.save(out/'heldout-pier-overlay.jpg',quality=94);rep={'views':rows,'limits':'Independent heldout actual landmark reprojection, partial occlusion; geometry does not represent surveyed dimensions; compare actual browser renders before adoption.'};(out/'heldout-report.json').write_text(json.dumps(rep,indent=2));print(rep)
