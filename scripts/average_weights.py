"""Average the weights of several trained models. usage: average_weights.py OUT IN1 IN2 ...   (then run recalibrate.py)"""
import sys,torch
from ultralytics import YOLO
out,*ps=sys.argv[1:]
cks=[torch.load(p,map_location='cpu',weights_only=False) for p in ps]
def net(c): return (c.get('ema') or c['model']).float()
sds=[net(c).state_dict() for c in cks]
avg={k:(sum(s[k] for s in sds)/len(sds) if v.is_floating_point() else v) for k,v in sds[0].items()}
c=cks[0]; m=net(c); m.load_state_dict(avg); c['model']=m.half(); c['ema']=None; torch.save(c,out)
