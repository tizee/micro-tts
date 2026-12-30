import sys,json; sys.path[:0]=['/tmp','experiments','training']
import numpy as np, soundfile as sf
from pathlib import Path
from secrets import SystemRandom
from scipy import signal
from bub import load,s
import rvc_compare as r
def ana(x):
    f=r.pitch(s,signal.resample_poly(x,16000,24000).astype('f'))[0].numpy(); m=min(len(f),len(x)//240); return f[:m],np.sqrt(np.mean(x[:m*240].reshape(-1,240)**2,1))/np.sqrt(np.mean(x**2))
def gate(mask,n): g=np.interp(np.arange(n)/240,np.arange(len(mask))+.5,mask.astype(float)); return np.convolve(g,np.hanning(361)/np.hanning(361).sum(),'same').clip(0,1)
def breaths(f,e):
    # Unvoiced stretch of 80+ ms that is soft and has near silence on at least one side: an inhale, not a consonant.
    z=np.r_[0,((f==0)&(e>.02)&(e<.25)).astype(int),0]; out=[]
    for a,b in np.flatnonzero(np.diff(z)).reshape(-1,2):
        if b-a>=8 and (e[max(0,a-6):a].min(initial=1)<.02 or e[b:b+6].min(initial=1)<.02): out.append((a,b))
    return out
def comb(x,f):
    t=np.arange(len(x)); v=f>0; h=np.interp(t/240,np.flatnonzero(v),f[v]); T=24000/h; a,b=np.interp(t-T,t,x),np.interp(t+T,t,x); g=gate(v,len(x)); return x*(1-g)+g*(.5*x+.25*a+.25*b)
if __name__=='__main__':
    print('unvoiced/voiced loudness, breaths:')
    K=json.load(open('runs/gsv/blind2/key.json'))
    for n,p in [('P3','runs/gsv/blind2/P3.wav'),('Q3','runs/gsv/blind2/Q3.wav'),('Q4','runs/gsv/blind2/Q4.wav'),('Q2 qwen+rvc','runs/gsv/blind2/Q2.wav'),('B','runs/rvc/B.wav'),('real 14','runs/ref-14.18.wav'),('real 727','runs/ref-727.47.wav'),('real 222','runs/ref-222.03.wav')]:
        x=load(p); f,e=ana(x); u=(f==0)&(e>.1); print(f'  {n:12s} median {20*np.log10(np.median(e[u])/np.median(e[f>0])):.1f} dB, p90 {20*np.log10(np.percentile(e[u],90)/np.median(e[f>0])):.1f} dB | breaths {[(round(a/100,2),round(b/100,2),round(float(e[a:b].max()),2)) for a,b in breaths(f,e)]}')
    x=load('runs/gsv/blind2/P3.wav'); f,e=ana(x); n=len(x); br=np.zeros(len(f),bool)
    for a,b in breaths(f,e): br[a-1:b+1]=1
    V={'original':x,'no-breath':x*(1-gate(br,n)),'highpass':signal.sosfiltfilt(signal.butter(4,140,'highpass',fs=24000,output='sos'),x),'soft-consonants':x*(1-.6*gate((f==0)&~br,n)),'comb':comb(x,f)}
    for k,y in V.items(): print(f'  change {k:16s} {20*np.log10(np.sqrt(np.mean((y-x)**2))/np.sqrt(np.mean(x**2))+1e-9):.1f} dB')
    o=Path('runs/gsv/isolate'); o.mkdir(exist_ok=False); q=list(V); SystemRandom().shuffle(q); key={}
    for i,k in enumerate(q,1): sf.write(o/f'{i}.wav',V[k]*min(1,.95/abs(V[k]).max()),24000); key[i]=k
    (o/'key.json').write_text(json.dumps(key,indent=1))
