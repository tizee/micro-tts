import sys,json; sys.path[:0]=['/tmp','experiments','training']
import numpy as np, soundfile as sf
from pathlib import Path
from scipy import signal
from iso import ana,breaths,gate
def level(x,win=.012): n=int(24000*win)|1; return np.sqrt(signal.fftconvolve(x**2,np.hanning(n)/np.hanning(n).sum(),'same').clip(1e-12))
def depop(x,cap_db=-7):
    """Cap air bursts at cap_db below the typical voiced level and soften breaths. Voiced sound is untouched."""
    f,e=ana(x); n=len(x); ref=np.median(e[f>0])*np.sqrt(np.mean(x**2)); air=1-gate(f>0,n); L=level(x); want=ref*10**(cap_db/20); g=np.minimum(1,want/L)
    br=np.zeros(len(f),bool)
    for a,b in breaths(f,e): br[max(0,a-1):b+1]=1
    g=np.where(gate(br,n)>.5,np.minimum(g,.35),g); w=np.hanning(289); g=signal.fftconvolve(np.pad(g,144,mode='edge'),w/w.sum(),'valid')
    y=x*(air*g+(1-air)); return signal.sosfiltfilt(signal.butter(4,90,'highpass',fs=24000,output='sos'),y),(L*air).max()/ref,(level(y)*air).max()/ref
if __name__=='__main__':
    from bub import load
    R=json.load(open('/tmp/pick.json')); T={l.split('|')[0].split('/')[-1][:-4]:l.rstrip('\n').split('|')[3] for l in open('runs/gsv/dataset/tomorin.list',encoding='utf8')}
    S=[r for r in R if r['steady']<.27]; print('spoken clips',len(S),'total %.0f s'%sum(r['sec'] for r in S)); o=Path('runs/dry'); o.mkdir(exist_ok=True); Q=[]
    for r in S:
        x=load(f"runs/gsv/dataset/wav/{r['id']}.wav"); y,a,b=depop(x); Q.append((a,r)); print(r['id'],f"{int(r['id'])/100:.0f}s",r['sec'],'F0',r['f0'],'HNR',r['hnr'],'burst %.2f -> %.2f'%(a,b),T[r['id']][:40])
    x=load('runs/ref-727.47.wav'); y,a,b=depop(x); print('ref727 burst %.2f -> %.2f'%(a,b)); g=.12/np.sqrt(np.mean(y**2)); sf.write(o/'ref727-before.wav',x*.12/np.sqrt(np.mean(x**2)),24000); sf.write(o/'ref727-after.wav',y*g,24000)
