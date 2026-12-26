"""Entirely original procedural PBR assets and illustrative visual screen frames."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import numpy as np,json,math
from scipy.ndimage import gaussian_filter
P=Path(__file__).resolve().parent;rng=np.random.default_rng(1640)
N=1024
def out(name,a): Image.fromarray(np.uint8(np.clip(a*255+.5,0,255))).save(P/name)
def normal(name,h,width,height,depth):
 dx=(np.roll(h,-1,axis=1)-np.roll(h,1,axis=1))*depth/(2*width/N);dy=-(np.roll(h,-1,axis=0)-np.roll(h,1,axis=0))*depth/(2*height/N);v=np.stack([-dx,-dy,np.ones_like(dx)],-1);v/=np.linalg.norm(v,axis=2,keepdims=True);out(name,v*.5+.5)
def field(blur):
 a=gaussian_filter(rng.normal(size=(N,N)),blur,mode='wrap');return a/max(a.std(),1e-9)
# Carved nickel accents: original stochastic vertical narrow parallel machining
# with occasional raised segments; not a scan or exact reproduction of the named vendor pattern.
x,y=np.meshgrid(np.arange(N)/N,np.arange(N)/N);xM=x*1.2;yM=y*2.4
pitch=.011;strip=(xM//pitch).astype(int);s=np.mod(xM,pitch)/pitch
groove=np.exp(-((s-.08)/.11)**2);h=.45-.40*groove
for i in np.unique(strip):
 k=rng.integers(1,7)
 for z in rng.uniform(0,2.4,k):
  length=rng.uniform(.018,.12);a=np.mod(yM-z,2.4);profile=np.clip(a/.012,0,1)*np.clip((length-a)/.012,0,1)
  h+=((strip==i)*profile*.35)*(1-.6*groove)
h+=.025*field((.3,2.5));base=.53+.03*field((6,.8))-.035*groove
out('carved-nickel-albedo.png',np.stack([base*1.02,base,base*.97],-1));normal('carved-nickel-normal.png',h,1.2,2.4,.0015)
out('carved-nickel-rough.png',np.clip(.31+.026*field((2,.3)),.20,.42))
# Dark polished stone; nearly black cabinet interior; subtle mineral speckles, not high-contrast marble.
base=.17+.008*field(1)+.009*field(10)+.005*field(35)
out('cabin-floor-albedo.png',np.stack([base*.97,base,base*1.03],-1));out('cabin-floor-rough.png',np.clip(.25+.02*field(1.2),.15,.35));normal('cabin-floor-normal.png',field(.8),1.2,1.2,.00010)
# Brushed door and trim material
base=.50+.018*field((16,.4))+.007*field((1,.5))
out('brushed-trim-albedo.png',np.stack([base*.99,base,base*1.02],-1));normal('brushed-trim-normal.png',field((12,.45)),1.2,1.2,.00012)
# Original screen loop, architectural pattern abstracted upward from simple original polygon shapes.
# Not traced vendor screenshot or copied multimedia, not meant as actual outside window.
W,H=768,448
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(n):return ImageFont.truetype(font,n,index=2)
def display_ceiling(i,n=16):
 t=i/(n-1);yy,xx=np.indices((H,W));u=xx/W;v=yy/H
 a=np.stack([.17+.22*v,.37+.28*v,.56+.28*v],-1)
 # subtle clouds made with continuous math, not photography.
 c=np.maximum(0,np.sin(12*u+6*v+2*np.pi*t)*np.sin(8*v-5*u+.6*np.pi*t))**3*.13
 a+=c[:,:,None]
 im=Image.fromarray(np.uint8(np.clip(a*255,0,255)));d=ImageDraw.Draw(im,'RGBA')
 # Four stylized blue geometric crystalline silhouettes converging around a traveling point;
 # intentionally a different original composition than photographed vendor animation.
 vp=np.array([W*.53+48*math.sin(math.pi*t),H*.46+22*math.sin(2*math.pi*t)])
 corners=[(np.array([-.15*W,-.08*H]),np.array([.24*W,-.08*H])),(np.array([1.12*W,.05*H]),np.array([1.10*W,.43*H])),(np.array([.22*W,1.09*H]),np.array([-.06*W,.92*H]))]
 for j,(a,b) in enumerate(corners):
  f=.61+.13*math.sin(2*math.pi*t+j);c=a+(vp-a)*f; e=b+(vp-b)*f
  poly=[tuple(a),tuple(b),tuple(e),tuple(c)]
  d.polygon(poly,fill=[(29,111,147,220),(60,147,167,225),(33,96,137,235)][j])
  for ii in range(1,7):
   k=ii/7;p=a*(1-k)+b*k;q=c*(1-k)+e*k;d.line([tuple(p),tuple(q)],fill=(179,221,235,120),width=2)
  for ii in range(1,8):
   k=((ii+t*2)%8)/8;p=a*(1-k)+c*k;q=b*(1-k)+e*k;d.line([tuple(p),tuple(q)],fill=(196,232,240,140),width=2)
 # stylized animated ascent indicator only; intentionally not copying brand identity
 d.ellipse((vp[0]-8,vp[1]-8,vp[0]+8,vp[1]+8),outline=(232,249,251,180),width=2)
 return im
for i in range(16):display_ceiling(i).save(P/f'ceiling-visual-{i:02}.png')
# Screen states: original and clearly illustrative. No real operational timing profile or control logic.
def monitor(i,n=16,destination=118):
 t=i/(n-1)
 im=Image.new('RGB',(768,560),(10,37,58));d=ImageDraw.Draw(im)
 d.rounded_rectangle((18,18,750,542),radius=18,outline=(78,164,193),width=3)
 d.text((44,38),'上海中心 · 观光',font=F(38),fill=(210,239,246));d.text((44,94),'SHANGHAI TOWER · OBSERVATION',font=F(20),fill=(128,198,218))
 # nominal destination labels only; progress is graphic not claim of actual per-floor readings
 d.text((54,157),'B2',font=F(103),fill=(229,248,249));d.text((436,157),f'{destination}F',font=F(103),fill=(229,248,249))
 d.line((79,305,688,305),fill=(52,83,101),width=12);d.line((79,305,79+609*t,305),fill=(94,214,231),width=12)
 x=79+609*t;d.ellipse((x-14,291,x+14,319),fill=(198,248,249))
 d.text((54,355),'546 m · 约 55 秒' if destination==118 else '约 54 秒 / 54 sec',font=F(60),fill=(224,246,248))
 d.text((57,460),'示意行程 / VISUAL RIDE DEMO',font=F(25),fill=(129,196,219))
 return im
for dest in [118,119]:
 for i in range(16):monitor(i,destination=dest).save(P/f'monitor-{dest}f-visual-{i:02}.png')
# factual capacity label; no OEM logo or safety instruction emulation.
im=Image.new('RGB',(512,240),(18,18,20));d=ImageDraw.Draw(im);d.text((34,24),'额定载重 / CAPACITY',font=F(24),fill=(224,220,201));d.text((30,72),'1600 kg',font=F(65),fill=(230,229,218));d.text((31,158),'21 人 / PERSONS',font=F(42),fill=(220,221,211));im.save(P/'capacity-factual.png')
# Original directional indicator (decorative symbol, not real button UI)
mp={'colorSpace':'Albedo and screens sRGB; roughness/normal noncolor, normals OpenGL +Y. All maps original and deterministic. No vendor image, photo or video pixels.',
'0':{'name':'candidate charcoal stone floor, actual exact stone unknown','albedo':'cabin-floor-albedo.png','rough':'cabin-floor-rough.png','normal':'cabin-floor-normal.png','metallic':0},
'1':{'name':'black polished ceiling backing','baseColorLinear':[.035,.035,.041],'roughness':.17,'metallic':.66},
'2':{'name':'graphite trim and shadow seams','baseColorLinear':[.025,.029,.033],'roughness':.22,'metallic':.65},
'3':{'name':'original nickel accent (supplier confirms family, relief approximated)','albedo':'carved-nickel-albedo.png','rough':'carved-nickel-rough.png','normal':'carved-nickel-normal.png','metallic':.88},
'4':{'name':'dark reflective upper panel/closed cabin doors; use actual reflection rays not baked reflections','baseColorLinear':[.043,.052,.066],'roughness':.10,'metallic':.72,'coatWeight':.32,'coatRoughness':.10},
'5':{'name':'satin dark band / handrail; exact rail form inferred','baseColorLinear':[.14,.16,.18],'roughness':.26,'metallic':.78},
'6':{'name':'satin steel jamb and landing doors','albedo':'brushed-trim-albedo.png','normal':'brushed-trim-normal.png','roughness':.25,'metallic':.87},
'7':{'name':'black gloss display bezel','baseColorLinear':[.015,.019,.025],'roughness':.15,'metallic':.28},
'8':{'name':'original abstract moving ceiling visual (not actual installation content)','frames':[f'ceiling-visual-{i:02}.png' for i in range(16)],'emissionStrength':1.65,'roughness':.15},
'9':{'name':'small warm spotlight lens','baseColorLinear':[.95,.60,.27],'emissionStrength':4.0,'roughness':.18},
'10':{'name':'original visual ride monitor (not actual machine UI)','frames':[f'monitor-118f-visual-{i:02}.png' for i in range(16)],'frames119f':[f'monitor-119f-visual-{i:02}.png' for i in range(16)],'emissionStrength':1.1,'roughness':.18},
'11':{'name':'factual capacity text, original typography','albedo':'capacity-factual.png','roughness':.34,'emissionStrength':.12},
'12':{'name':'optional subtle amber circular fixture; not interactive controls','baseColorLinear':[.78,.46,.09],'roughness':.30,'emissionStrength':.20},
'13':{'name':'cool low luminous edge from B2 observation, exact implementation inferred','baseColorLinear':[.20,.62,.90],'emissionStrength':2.5,'roughness':.30}}
(P/'cabin-materials-public.json').write_text(json.dumps(mp,indent=2))
