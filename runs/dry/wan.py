import sys; sys.path[:0]=['/tmp','experiments','training']
import numpy as np
from bub import load,track
from scipy import signal
P={'4 original':'runs/gsv/isolate/4.wav','1 comb':'runs/gsv/isolate/1.wav'}
def hnr(x,f):
    # Harmonics-to-noise ratio per 10 ms from the autocorrelation peak at the pitch period (Boersma).
    N=1200; w=np.hanning(N); W=np.fft.irfft(abs(np.fft.rfft(w,4096))**2); o=np.full(len(f),np.nan)
    for i,h in enumerate(f):
        c=i*240
        if h<=0 or c<N//2 or c+N//2>len(x): continue
        z=x[c-N//2:c+N//2]; a=np.fft.irfft(abs(np.fft.rfft((z-z.mean())*w,4096))**2); T=24000/h; k=slice(int(T*.92),int(T*1.08)+2); q=np.clip((a[k]/W[k]).max()/(a[0]/W[0]),1e-3,.9999); o[i]=10*np.log10(q/(1-q))
    return o
if __name__=='__main__':
    T={}
    for n,p in P.items(): x=load(p); f,q=track(x); T[n]=(f,q,hnr(x,f)); v=f>0; print(n,'HNR median %.1f dB, p10 %.1f'%(np.nanmedian(T[n][2]),np.nanpercentile(T[n][2],10)))
    for n,p in (('B','runs/rvc/B.wav'),('Q3 tuned','runs/gsv/blind2/Q3.wav'),('Q2 qwen+rvc','runs/gsv/blind2/Q2.wav'),('P1 tuned8','runs/gsv/blind2/P1.wav'),('real 14','runs/ref-14.18.wav'),('real 338','runs/ref-338.66.wav'),('real 727','runs/ref-727.47.wav'),('v1 tiny 06','runs/vocoder/v1/06-tiny.wav'),('v1 source 06','runs/vocoder/v1/06-source.wav')):
        x=load(p); f,_=track(x); h=hnr(x,f); print(f'{n:14s} HNR median {np.nanmedian(h):.1f} dB, p10 {np.nanpercentile(h,10):.1f}')
    print('t | F0 | cycle similarity low, 1-4k | HNR orig -> comb'); f,q,h=T['4 original']; g=T['1 comb'][2]
    for i in range(128,186,2): print(f'{i/100:.2f} {f[i]:5.0f} | {q[0,i]:.2f} {q[1,i]:.2f} | {h[i]:5.1f} -> {g[i]:5.1f}')
