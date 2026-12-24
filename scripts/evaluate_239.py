import numpy as np,cv2,json
from pathlib import Path
from PIL import Image,ImageDraw
p=Path('qa239-actual');W=512
def im(f):return np.asarray(Image.open(f).convert('RGB').resize((W,W),Image.Resampling.LANCZOS),float)/255
def eval_mask(mask,ref,b,a):return {'pixels':int(mask.sum()),'before':float(np.abs(b-ref)[mask].mean()),'after':float(np.abs(a-ref)[mask].mean())}
near=[];west=[]
for i,c in enumerate(json.load(open('near11-qa-cases.json'))):
 v=c['view'];f=Path('direct-near-11/holdout/images')/v['name'];rgba=np.asarray(Image.open(f).convert('RGBA').resize((W,W),Image.Resampling.LANCZOS));ref=rgba[:,:,:3]/255;mask=cv2.erode(np.uint8(rgba[:,:,3]>240),np.ones((3,3),np.uint8))>0
 near.append({'i':i,'id':c['id'],'heading':c['heading'],**eval_mask(mask,ref,im(p/f'before-near-{i}.png'),im(p/f'after-near-{i}.png'))})
for i,c in enumerate(json.load(open('west-qa-inputs/west-cases.json'))):
 id=c['id'];ref=im(Path('west-qa-inputs')/(id+'-ref.jpg'));mask=np.asarray(Image.open(Path('west-qa-inputs')/(id+'-mask.png')))>128;west.append({'i':i,'id':id,**eval_mask(mask,ref,im(p/f'before-west-{i}.png'),im(p/f'after-west-{i}.png'))})
def summ(rs):return {k:float(np.mean([r[k] for r in rs])) for k in ['before','after']}
r={'near11':near,'west':west,'aggregate':{'near11':summ(near),'west':summ(west)},'limits':'Actual WebGL exact whole-photo holdouts, frozen static source masks. Day/night appearance inferred and not independently validated.'};json.dump(r,open('qa239-evaluation.json','w'),indent=2);print(r)
sheet=Image.new('RGB',(1024,540*4),(242,242,242));d=ImageDraw.Draw(sheet)
for j,mode in enumerate(['day-70','day-125','night-70','night-125']):
 for k,tag in enumerate(['before','after']):
  label=mode+' '+tag;d.text((k*512+8,j*540+8),label,fill='black');sheet.paste(Image.open(p/f'{tag}-relight-{mode}.png').convert('RGB'),(k*512,j*540+28))
sheet.save('Bund-239-Inferred-Lighting-Comparison.jpg',quality=91)
