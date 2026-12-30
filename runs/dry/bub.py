import sys,json; sys.path[:0]=['experiments','training']
import numpy as np, soundfile as sf, onnxruntime as ort
from scipy import signal
import rvc_compare as r
s=ort.InferenceSession(str(r.ASSETS/'rmvpe.onnx'),providers=['CPUExecutionProvider'])
def load(p): x,sr=sf.read(p,dtype='float32'); return signal.resample_poly(x,24000,sr) if sr!=24000 else x
def track(x):
    # Per 10 ms: F0 and cycle-to-cycle similarity (1 = perfectly regular voice), low band and 1-4 kHz.
    f=r.pitch(s,signal.resample_poly(x,16000,24000).astype('f'))[0].numpy(); B=[signal.sosfiltfilt(signal.butter(4,b,'bandpass',fs=24000,output='sos'),x) for b in ((80,1000),(1000,4000))]; q=np.full((2,len(f)),np.nan)
    for i,h in enumerate(f):
        c=i*240
        if h<=0 or c<400 or c+900>len(x): continue
        T=24000/h
        for k,y in enumerate(B):
            a=y[c-240:c+240]; q[k,i]=max((a@y[c-240+L:c+240+L])/np.sqrt((a@a)*(y[c-240+L:c+240+L]@y[c-240+L:c+240+L])+1e-12) for L in range(int(T*.9),int(T*1.1)+2))
    return f,q
def rough(x):
    f,q=track(x); v=f>0; in_=v&np.roll(v,3)&np.roll(v,-3); e=np.sqrt(signal.convolve(x**2,np.ones(480)/480,'same'))[::240][:len(f)]; in_[:len(e)]&=e>.3*np.sqrt(np.mean(x**2)); d=in_&(q[0]<.8)
    runs=np.flatnonzero(np.diff(np.r_[0,d.astype(int),0])).reshape(-1,2); j=np.abs(np.diff(np.log2(np.where(v,f,np.nan))*12)); return d.sum()/max(1,in_.sum()),np.nanmean(q[1][in_]),[(round(a/100,2),int(b-a)*10) for a,b in runs if b-a>=2],int(np.nansum(j>1.5))
if __name__=='__main__':
    K=json.load(open('runs/gsv/blind/key.json'))
    for n,p in [('B','runs/rvc/B.wav'),*((f'{k} {v}',f'runs/gsv/blind/{k}.wav') for k,v in sorted(K.items())),('qwen review before RVC','runs/rvc/review.wav')]:
        a,b,c,j=rough(load(p)); print(f'{n:26s} irregular voiced frames {a:.3f} | 1-4k regularity {b:.2f} | pitch jumps {j} | at (s, ms) {c}')
