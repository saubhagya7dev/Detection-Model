"""Build from the repository's visible clips. Run with .venv/bin/python."""
import sys, random, hashlib, csv, math
from pathlib import Path
from collections import defaultdict, Counter
import cv2, numpy as np, mcos_decoder
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
import torch
from detector import inference_model,CLASSES,transform
cv2.setNumThreads(1)
rng=random.Random(239)
device='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(4)
model=inference_model(torch.load(root/'models/V.pt',map_location='cpu',weights_only=True),device)
splits=['train','val','test']
seen=set()
records=[]
clips=[]
for s in splits:
 for folder in ['images','labels']:
  (out/folder/s).mkdir(parents=True,exist_ok=True)
def save(im,name,s,label,path,i,roi):
 data=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
 digest=hashlib.sha256(data).hexdigest()
 if digest in seen:return False
 seen.add(digest)
 (out/'images'/s/(name+'.jpg')).write_bytes(data)
 (out/'labels'/s/(name+'.txt')).write_text(label)
 records.append(dict(id=name,split=s,category=CLASSES[int(label[0])] if label else 'background',source=path.name,frame=i,roi=roi,sha256=digest,score='',prediction=''))
 return True
pools=defaultdict(list)
for cls,(cat,total) in enumerate(zip(CLASSES,[5000,3000,5000,1000])):
 paths=sorted((root/'datasets/aerial_v1_Dataset/videos/Video_V').glob(f'V_{cat}_*.mp4'))
 rng.shuffle(paths)
 for p in paths:
  a=mcos_decoder.load_groundtruth(str(p.with_name(p.stem+'_LABELS.mat')))
  n=int(cv2.VideoCapture(str(p)).get(7))
  if abs(n-len(a))>1 or not any(a):
   print('skip',p.name,n,len(a));continue
  valid=[i for i,b in enumerate(a[:n]) if b and min(b[2:])>0]
  if valid: pools[cat].append((p,a,valid))
 data=pools[cat]; k=round(.15*len(data))
 for s,group,quota in zip(splits,[data[2*k:],data[:k],data[k:2*k]],[total*7//10,total*15//100,total*15//100]):
  group.sort(key=lambda t:len(t[2]))
  for j,(p,a,valid) in enumerate(group):
   clips.append((p.name,s))
   take=min(len(valid),round(quota/(len(group)-j)))
   selected=set(valid[int((v+.5)*len(valid)/take)] for v in range(take))
   extra=set(valid[int((v+.5)*len(valid)/50)] for v in range(50))
   cap=cv2.VideoCapture(str(p))
   for i in range(max(valid)+1):
    if not cap.grab(): break
    if i not in selected|extra:continue
    ok,im=cap.retrieve()
    if not ok: continue
    h,w=im.shape[:2]
    x,y,bw,bh=a[i]; l=max(x-1,0); t=max(y-1,0); r=min(x-1+bw,w); b=min(y-1+bh,h)
    if l>=r or t>=b:continue
    name=f'{p.stem}_{i:05}'
    if i in selected:
     label=f'{cls} {(l+r)/2/w:.8f} {(t+b)/2/h:.8f} {(r-l)/w:.8f} {(b-t)/h:.8f}\n'
     quota-=int(save(im,name,s,label,p,i,'full'))
    if i in extra:
     options=[]
     for size in (320,256,192,160):
      for u in [0,w-size]:
       for v in [0,h-size]:
        if u+size<=l-24 or u>=r+24 or v+size<=t-24 or v>=b+24:
         options.append((u,v,size))
      if len(options)>=2:break
     if options:
      u,v,size=rng.choice(options)
      crop=im[v:v+size,u:u+size]
      if crop.std()>1:
       pools[s].append((crop.copy(),name+'_bg',s,'',p,i,f'{u} {v} {size} {size}'))
   cap.release()
  print(s,cat,'shortfall',quota,'crops',len(pools[s]),flush=True)
with torch.inference_mode():
 for s,q in zip(splits,[4200,900,900]):
  pool=pools[s];rng.shuffle(pool)
  scored=[]
  for j in range(0,len(pool),32):
   batch=pool[j:j+32]
   x=torch.stack([transform(a[0],416) for a in batch]).to(device)
   y=model(x).reshape(len(batch),-1,9)
   prob,c=y[:,:,5:].softmax(-1).max(-1)
   scores,idx=(prob*y[:,:,4].sigmoid()).max(-1)
   for a,score,k in zip(batch,scores.tolist(),c.gather(1,idx[:,None]).flatten().tolist()):
    scored.append((score,k,a))
  # Reserve up to one third for actual model alarms, sample remaining candidates uniformly.
  alarms=sorted([a for a in scored if a[0]>=.30],key=lambda a:-a[0])[:q//3] if s=='train' else []
  chosen={a[2][1] for a in alarms}
  for score,k,a in alarms+[v for v in scored if v[2][1] not in chosen]:
   if save(*a):
    records[-1].update(score=f'{score:.6f}',prediction=CLASSES[k])
    q-=1
   if not q:break
  print(s,'negative shortfall',q,flush=True)
with (out/'metadata.csv').open('w') as f:
 writer=csv.DictWriter(f,fieldnames=records[0]);writer.writeheader();writer.writerows(records)
print(len(records),Counter(x['category'] for x in records))
