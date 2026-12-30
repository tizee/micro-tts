import numpy as np, soundfile as sf, torch, acoustic as a, vocoder
from scipy import signal
from pathlib import Path
net=vocoder.load_int8(a.Acoustic(),a.MODEL); voc=vocoder.load_int8()
for d in ('listen','mixed'):
    for p in sorted(Path(f'runs/acoustic/{d}').glob('?.txt')):
        y=a.synthesize(p.read_text().strip(),net,voc).numpy(); sf.write(p.with_suffix('.wav'),y*min(.12/np.sqrt(np.mean(y**2)),.95/abs(y).max()),24000)
def puffs(x,hz):
    # Unvoiced 40 ms blocks: level below 300 Hz and full-band level, both against the clip's voiced level.
    lo=signal.sosfiltfilt(signal.butter(4,300,'low',fs=24000,output='sos'),x); L=[];F=[]
    n=min(len(hz),len(x)//240); v=np.concatenate([x[i*240:i*240+240] for i in range(n) if hz[i]>0]); ref=np.sqrt((v**2).mean())
    for i in range(0,n-4):
        if (hz[max(0,i-2):i+6]>0).any(): continue
        L.append(20*np.log10(np.sqrt((lo[i*240:i*240+960]**2).mean())/ref+1e-6)); F.append(20*np.log10(np.sqrt((x[i*240:i*240+960]**2).mean())/ref+1e-6))
    return L,F
C=torch.load(a.DATA,weights_only=True)[-20:]; S={k:([],[]) for k in ('teacher','vocoder from teacher','model, no noise','model, noise')}
from corpus import rows; t=dict(rows())
real=torch.randn
with torch.inference_mode():
    for c in C:
        x,_=sf.read(f"runs/corpus2/target/{c['name']}.wav"); hz=c['f0'].numpy(); m=c['mel'].float()
        x2=voc(vocoder.inputs(m[None],vocoder.fill(c['f0'])[None],(c['f0']>0).float()[None]))[0].numpy()
        b=a.collate([c],'cpu'); h,_=net.encode(b['symbols'],b['tones']); y,q,v=net.decode(h,b['index'],b['place']); z=300*torch.exp(q[0]/4)*(v[0]>0)
        out={'vocoder from teacher':(x2,hz)}
        for k,s in (('model, no noise',0),('model, noise',.3)): torch.manual_seed(0); out[k]=(voc(vocoder.inputs(y+s*torch.randn_like(y)*(z<=0),vocoder.fill(z)[None],(z>0).float()[None]))[0].numpy(),z.numpy())
        full=vocoder.analyze(Path(f"runs/corpus2/target/{c['name']}.wav"),SESS:=globals().setdefault('SESS',vocoder.pitch_session())); out['teacher']=(full[0].numpy(),full[2].numpy())
        for k,(w,f) in out.items(): l,g=puffs(w,f); S[k][0].extend(l); S[k][1].extend(g)
for k,(l,g) in S.items(): print(f'{k:22s} unvoiced blocks {len(l):4d}  below 300 Hz dB 50/90/99%',np.percentile(l,[50,90,99]).round(1),' full band',np.percentile(g,[50,90,99]).round(1))
