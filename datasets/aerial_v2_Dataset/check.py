"""Validate the export and generate review sheets and manifests."""
import csv,hashlib,collections,random,math
from pathlib import Path
import cv2,numpy as np
d=Path(__file__).resolve().parent
rows=list(csv.DictReader((d/'metadata.csv').open()))
sources={}
counts=collections.Counter()
alarms=[]
review=d/'review'
review.mkdir(exist_ok=True)
for a in rows:
 s=a['split']; n=a['id']; p=d/'images'/s/(n+'.jpg')
 assert sources.setdefault(a['source'],s)==s
 raw=p.read_bytes()
 assert hashlib.sha256(raw).hexdigest()==a['sha256']
 assert cv2.imdecode(np.frombuffer(raw,np.uint8),1) is not None
 lab=(d/'labels'/s/(n+'.txt')).read_text().split()
 if a['category']=='background':
  assert not lab
  if float(a['score'])>=.3:alarms.append(a)
 else:
  k,x,y,w,h=map(float,lab)
  assert ['AIRPLANE','BIRD','DRONE','HELICOPTER'][int(k)]==a['category']
  assert w>0 and h>0 and x-w/2>=-1e-6 and x+w/2<=1.000001 and y-h/2>=-1e-6 and y+h/2<=1.000001
 counts[s,a['category']]+=1
assert len(set(x['sha256'] for x in rows))==len(rows)==len(list(d.glob('images/*/*.jpg')))==len(list(d.glob('labels/*/*.txt')))
print(len(rows),len(sources),counts)
print('alarms',len(alarms),collections.Counter(a['split'] for a in alarms))
with (d/'sources.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['file','split','collection']);w.writerows((p,s,'https://doi.org/10.5281/zenodo.5500576') for p,s in sorted(sources.items()))
alarms.sort(key=lambda a:-float(a['score']))
with (review/'candidates.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])+['sheet','cell']);w.writeheader()
 for i,a in enumerate(alarms):w.writerow(dict(a,sheet=i//100,cell=i%100))
def sheet(group,path,sz):
 canvas=np.zeros((sz*10,sz*10,3),np.uint8)
 for i,a in enumerate(group):
  p=d/'images'/a['split']/(a['id']+'.jpg')
  im=cv2.imread(str(p))
  label=(d/'labels'/a['split']/(a['id']+'.txt')).read_text()
  if label:
   k,x,y,w,h=map(float,label.split());H,W=im.shape[:2]
   cv2.rectangle(im,(int(W*(x-w/2)),int(H*(y-h/2))),(int(W*(x+w/2)),int(H*(y+h/2))),(0,255,0),3)
  r,c=divmod(i,10)
  canvas[r*sz:(r+1)*sz,c*sz:(c+1)*sz]=cv2.resize(im,(sz,sz),interpolation=cv2.INTER_AREA)
 assert cv2.imwrite(str(path),canvas)
for i in range(0,len(alarms),100):sheet(alarms[i:i+100],review/f'{i//100}.jpg',110)
sheet(random.Random(7).sample([a for a in rows if not a['score']],100),review/'sample.jpg',110)
for s in ('train','val','test'):
 safe=[a for a in rows if a['split']==s and (not a['score'] or (float(a['score'])<.3 and not a['source'].startswith('V_BIRD_')))]
 (d/f'{s}.txt').write_text(''.join(f"./images/{s}/{a['id']}.jpg\n" for a in safe))
 print('screened',s,len(safe))
for filename,screened in [('data.yaml',False),('screened.yaml',True)]:
 config=[f'path: {d}']
 for s in ('train','val','test'):
  config.append(f'{s}: '+(s+'.txt' if screened else 'images/'+s))
 config.extend(['names:', '  0: AIRPLANE','  1: BIRD','  2: DRONE','  3: HELICOPTER'])
 (d/filename).write_text('\n'.join(config)+'\n')
