"""Original procedural materials, deterministic. No reference-photo pixels."""
import numpy as np,json
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter
from pathlib import Path
P=Path(__file__).resolve().parent;P.mkdir(exist_ok=True)
N=1024;rng=np.random.default_rng(118)
def write(name,x):Image.fromarray(np.clip(x*255+.5,0,255).astype('uint8')).save(P/name)
def field(n,blur):
 a=gaussian_filter(rng.normal(size=(n,n)),blur,mode='wrap');return a/(a.std()+1e-9)
def normal(name,h,meters,depth):
 dx=(np.roll(h,-1,1)-np.roll(h,1,1))*depth/(2*meters/N);dy=-(np.roll(h,-1,0)-np.roll(h,1,0))*depth/(2*meters/N)
 a=np.dstack([-dx,-dy,np.ones_like(h)]);a/=np.linalg.norm(a,axis=-1,keepdims=True);write(name,a*.5+.5)
y,x=np.indices((N,N));X=x/N;Y=y/N
# 3x3 80cm stone slabs over 2.4m square; slight dark neutral brown-grey variation.
joints=np.minimum.reduce([np.mod(X*3,1),1-np.mod(X*3,1),np.mod(Y*3,1),1-np.mod(Y*3,1)])*.8
grout=joints<.0015
stoneid=(X*3).astype(int)+(Y*3).astype(int)*3; slab=rng.uniform(-.025,.025,9)[stoneid]
n=.009*field(N,1.1)+.007*field(N,7)+.006*field(N,32)
base=.28+slab+n
a=np.stack([base*1.015,base,base*.97],-1);a[grout]=[.18,.18,.17];write('floor-albedo.png',a)
rough=np.clip(.23+.024*field(N,1.3),.12,.40);rough[grout]=.63;write('floor-rough.png',rough)
h=gaussian_filter((~grout).astype(float),.7,mode='wrap')+field(N,1)*.025;normal('floor-normal.png',h,2.4,.0016)
# 1.2m repeat: 1.2x0.6 metal panel seam, ~40mm perforation pitch, inferred 20mm holes.
mx=X*1.2;my=Y*1.2; pitch=.04
row=np.floor(my/pitch);xx=np.mod(mx+row*.02,pitch)-.02;yy=np.mod(my,pitch)-.02
r=np.sqrt(xx**2+yy**2);hole=r<.0095
seam=(np.minimum(mx,1.2-mx)<.0025)|(np.minimum(np.mod(my,.6),.6-np.mod(my,.6))<.0025)
# seamless holes + seams; holes are actual acoustic pattern appearance, not perforated geometry.
steel=.43+.007*field(N,.6)+.008*field(N,12);a=np.stack([steel*.98,steel,steel*1.02],-1);a[hole]=[.045,.046,.047];a[seam]=[.10,.10,.11];write('ceiling-albedo.png',a)
rough=np.full((N,N),.37);rough[hole]=.8;rough[seam]=.60;write('ceiling-rough.png',rough)
metal=np.full((N,N),.72);metal[hole|seam]=0;write('ceiling-metal.png',metal)
h=gaussian_filter((~(hole|seam)).astype(float),.8,mode='wrap');normal('ceiling-normal.png',h,1.2,.003)
# Supplier reference describes turquoise wall with evenly distributed luminous dots; 119F dimple wall dark.
x,y=np.meshgrid(np.arange(N)/N,np.arange(N)/N);pitch=.075; rr=np.hypot((x+.0375*np.floor(y/pitch))%pitch-pitch/2,y%pitch-pitch/2)
dot=np.exp(-(rr/.011)**4); dark=np.maximum(0,.16-.09*dot);write('119f-wall-albedo.png',np.stack([dark,dark,dark*1.03],-1));normal('119f-wall-normal.png',gaussian_filter(1-dot,1),1,.002)
turq=np.stack([.08+.19*dot,.29+.60*dot,.31+.56*dot],-1);write('b2-wall-albedo.png',turq);write('b2-wall-emission.png',np.stack([.04*dot,.65*dot,.65*dot],-1))
# Original illustrative direction UI; exact real touchscreen appearance unknown. No logos.
im=Image.new('RGB',(1024,640),(15,25,30));d=ImageDraw.Draw(im)
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def F(n):return ImageFont.truetype(font,n,index=2)
d.text((55,32),'城市方位  CITY DIRECTIONS',font=F(38),fill=(222,234,231))
d.text((56,92),'上海中心  SHANGHAI TOWER · 118F',font=F(22),fill=(137,187,188))
cx,cy=512,354;R=200
for rad in [R,R-30,R/2]:d.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),outline=(73,106,110),width=2)
for a,l in [(0,'北  N'),(90,'东  E'),(180,'南  S'),(270,'西  W')]:
 t=np.radians(a);x1=cx+R*np.sin(t);y1=cy-R*np.cos(t);d.line((cx,cy,x1,y1),fill=(90,115,114),width=2);d.text((x1-28,y1-18),l,font=F(18),fill=(230,235,225))
def bearing(lat,lon):
 p1,p2=np.radians([31.234,lat]);dl=np.radians(lon-121.505);return (np.degrees(np.arctan2(np.sin(dl)*np.cos(p2),np.cos(p1)*np.sin(p2)-np.sin(p1)*np.cos(p2)*np.cos(dl)))+360)%360
cities=[('北京 · BEIJING',39.9,116.4),('东京 · TOKYO',35.68,139.69),('新加坡 · SINGAPORE',1.35,103.82),('伦敦 · LONDON',51.5,-.12)]
for name,lat,lon in cities:
 a=bearing(lat,lon);t=np.radians(a);xx=cx+165*np.sin(t);yy=cy-165*np.cos(t);d.line((cx,cy,xx,yy),fill=(73,190,173),width=4);d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=(149,236,215));x=xx+(14 if xx>cx else -205);d.text((x,yy-14),name,font=F(17),fill=(198,223,218))
d.text((56,591),'示意方位 / Illustrative bearings',font=F(21),fill=(133,165,163));im.save(P/'direction-ui-original.png')
m={'textureColorSpace':'Albedo sRGB, all scalar/normal maps non-color. Normal maps OpenGL +Y. Source photo pixels never used.',
'0':{'name':'original polished dark stone','albedo':'floor-albedo.png','rough':'floor-rough.png','normal':'floor-normal.png','metallic':0,'repeatM':2.4},
'1':{'name':'original perforated acoustic metal','albedo':'ceiling-albedo.png','rough':'ceiling-rough.png','metal':'ceiling-metal.png','normal':'ceiling-normal.png','repeatM':1.2},
'2':{'name':'recess housing satin dark metal','baseColorLinear':[.075,.078,.08],'metallic':.7,'roughness':.36},
'3':{'name':'recess dark lens/speaker; not uniformly emissive','baseColorLinear':[.035,.037,.04],'metallic':.15,'roughness':.34},
'4':{'name':'charcoal pedestal','baseColorLinear':[.07,.075,.078],'metallic':.5,'roughness':.31},
'5':{'name':'brushed stainless','baseColorLinear':[.42,.44,.46],'metallic':.9,'roughness':.28},
'6':{'name':'black polymer or screen surround','baseColorLinear':[.018,.02,.022],'roughness':.29},
'7':{'name':'dark inset optical lens','baseColorLinear':[.025,.055,.063],'metallic':.20,'roughness':.10,'ior':1.49},
'8':{'name':'illustrative direction display NOT exact UI','albedo':'direction-ui-original.png','roughness':.22,'emissionStrength':.35},
'10':{'name':'119F dark polished stone','baseColorLinear':[.095,.09,.085],'roughness':.23},
'11':{'name':'B2 polished cream stone','baseColorLinear':[.55,.51,.43],'roughness':.22},
'12':{'name':'hall perforated metallic ceiling','albedo':'ceiling-albedo.png','roughness':.42,'metallic':.6},
'13':{'name':'119F original dark dimple metal finish','albedo':'119f-wall-albedo.png','normal':'119f-wall-normal.png','metallic':.7,'roughness':.34},
'14':{'name':'B2 original turquoise dot wall','albedo':'b2-wall-albedo.png','emission':'b2-wall-emission.png','emissionStrength':.6,'roughness':.25},
'15':{'name':'bounded blue cabin wall','baseColorLinear':[.018,.028,.055],'metallic':.55,'roughness':.32},
'16':{'name':'illustrative opaque blue ceiling display','baseColorLinear':[.06,.15,.30],'emissionStrength':1.1,'roughness':.34}}
(P/'materials-public.json').write_text(json.dumps(m,indent=2))
