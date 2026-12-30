import numpy as np, torch, acoustic as a, vocoder
from vocoder import fill, inputs
net=vocoder.load_int8(a.Acoustic(),a.VOICE); voc=vocoder.load_int8()
def parts(t):
    ph=a.phonemes(t); s=torch.tensor([[a.INDEX[p[0]] for p in ph]])
    x,l=net.encode(s,torch.tensor([[p[1] for p in ph]])); fr=torch.maximum(torch.expm1(l[0]).round().long(),torch.tensor([0 if p[2]<0 else 2 for p in ph]))
    ix,pl=a.expand(fr); m,p,v=net.decode(x,ix[None],pl[None]); return m,300*torch.exp(p[0]/4)*(v[0]>0)
def rep(x,hz):
    out=[]
    for i in range(2,min(len(hz),len(x)//240)-3):
        if (hz[i-1:i+3]>0).any(): continue
        p,q=x[i*240-240:i*240+240],x[i*240:i*240+480]; e=np.sqrt((p**2).mean()*(q**2).mean())
        if 20*np.log10(np.sqrt((q**2).mean())+1e-9)>-65: out.append(float((p*q).mean()/e))
    return np.array(out)
T=[open(f'runs/acoustic/listen/{i}.txt').read().strip() for i in range(1,9)]
with torch.inference_mode():
    P=[parts(t) for t in T]
    for s in (0,.1,.2,.3,.5):
        torch.manual_seed(0); R=[]; V=[]
        for m,hz in P:
            un=(hz<=0).float(); y=voc(inputs(m+s*torch.randn_like(m)*un,fill(hz)[None],(hz>0).float()[None]))[0].numpy(); R.append(rep(y,hz.numpy()))
        R2=R[1]; R=np.concatenate(R); print(f'noise {s}: frames repeating every 10 ms >0.6: sentence 2 {int((R2>.6).sum())*10} ms, all 8 {int((R>.6).sum())*10} of {len(R)*10} ms, median {np.median(R):.2f}')
import soundfile as sf
from pathlib import Path
o=Path('runs/acoustic/breath'); o.mkdir(exist_ok=True)
with torch.inference_mode():
    for i in (2,4):
        m,hz=P[i-1]; un=(hz<=0).float(); torch.manual_seed(0)
        y=voc(inputs(m+.3*torch.randn_like(m)*un,fill(hz)[None],(hz>0).float()[None]))[0].numpy()
        sf.write(o/f'{i}-breath.wav',y*min(.12/np.sqrt(np.mean(y**2)),.95/abs(y).max()),24000)
        y=a.synthesize(T[i-1],net,voc).numpy(); sf.write(o/f'{i}-silent.wav',y*min(.12/np.sqrt(np.mean(y**2)),.95/abs(y).max()),24000)
