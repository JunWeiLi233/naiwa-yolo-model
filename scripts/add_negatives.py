"""Add mined pictures without 奶蛙 to a dataset, leaving out anything too similar to the other splits.

usage: add_negatives.py MINED SRC NEW     MINED holds mine.json and img/
"""
import json,random,shutil,sys,torch,numpy as np
from pathlib import Path
from PIL import Image
from transformers import AutoImageProcessor,AutoModel
S,src,dst=map(Path,sys.argv[1:4])
p=AutoImageProcessor.from_pretrained('facebook/dinov2-small',local_files_only=True);M=AutoModel.from_pretrained('facebook/dinov2-small',local_files_only=True).to('mps').eval()
def emb(L):
    o=[]
    for i in range(0,len(L),32):
        with torch.no_grad():e=M(**p(images=[Image.open(f).convert('RGB').resize((224,224)) for f in L[i:i+32]],return_tensors='pt',do_resize=False,do_center_crop=False).to('mps')).last_hidden_state[:,0]
        o.append(torch.nn.functional.normalize(e,dim=1).cpu().numpy())
    return np.concatenate(o)
A=[a for a in json.load(open(S/'mine.json')) if a['name'] not in {f'mine_{x}.jpg' for x in('1060','2208','0345','2162','0743')}]
rng=random.Random(0);hot=[a for a in A if a['conf']>0];cold=[a for a in A if a['conf']==0];rng.shuffle(cold);A=hot+cold[:800]
E=emb([S/'img'/a['name'] for a in A]);meta=json.load(open(src/'meta.json'))
T={s:emb(sorted((src/'images'/s).glob('*.jpg'))) for s in('train','val','test')}
rng2=random.Random(1);side=['test' if rng2.random()<.2 else 'train' for _ in A]
te=np.array([s=='test' for s in side]);keep=[]
for i,a in enumerate(A):
    against=np.concatenate([T['val'],T['train']] if te[i] else [T['val'],T['test'],E[te]])
    keep.append((E[i]@against.T).max()<=.75)
print('dropped as repeats',len(A)-sum(keep))
shutil.copytree(src,dst)
for a,s,k in zip(A,side,keep):
    if not k:continue
    shutil.copy(S/'img'/a['name'],dst/'images'/s/a['name']);(dst/'labels'/s/a['name']).with_suffix('.txt').write_text('');meta[a['name']]=dict(kind='other',group=a['name'],src='bqb',split=s)
# trim to an exact 80/20
n=len(meta);t=[x for x,m in meta.items() if m['split']=='test'];ex=len(t)-round(.2*n);print('test excess',ex)
json.dump(meta,open(dst/'meta.json','w'),ensure_ascii=False)
(dst/'data.yaml').write_text((src/'data.yaml').read_text().replace(src.name,dst.name))
from collections import Counter;c=Counter(m['split'] for m in meta.values());print(c,c['test']/n)
near=np.argsort(-(E@T['train'][[i for i,f in enumerate(sorted((src/'images/train').glob('*.jpg'))) if meta[f.name]['kind']!='other']].T).max(1))[:84]
(S/'n.txt').write_text('\n'.join(str(S/'img'/A[i]['name']) for i in near))
