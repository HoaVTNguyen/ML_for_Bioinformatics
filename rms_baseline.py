"""Amplitude baseline: global RMS envelope of HD-sEMG vs BSS neural drive, same metric as CNN evaluation."""
import sys, os, re, numpy as np, joblib, scipy.signal as ss, json
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))  # folder that holds this script
def smooth(x, hws=400, fs=2048, st=20):
    n=int(fs*hws/1000/st); w=ss.windows.hann(n); w/=w.sum()
    return ss.convolve(np.asarray(x,float).ravel(), w, mode="same")
def metrics(y_raw, x_raw):
    y=smooth(y_raw); x=smooth(x_raw)
    a=float(x@y/(x@x)); yh=a*x
    r=float(np.corrcoef(y,yh)[0,1]); rmse=float(np.sqrt(np.mean((y-yh)**2)))
    return a, r, rmse/float(y.max()-y.min())
out=[]
for p in sys.argv[1:]:
    f=os.path.basename(p); m=re.match(r"([AB])_d(\d)_uc(\d+)_(\d+)_([A-Z]+)_",f)
    d=joblib.load(p)
    for seg in (1,2,3):
        s=d[seg]; emg=s["EMGs"]; sp=s["Spikes"]
        cst=np.minimum(sp.sum(1),4)            # same 4-head capped CST as CNN evaluation
        rms=np.sqrt((emg.astype(np.float64)**2).mean(axis=(1,2)))
        a,r,n=metrics(cst,rms)
        out.append(dict(dataset=m[1],session=int(m[2]),subject=int(m[3]),intensity=int(m[4]),muscle=m[5],segment=seg,
                        R=r,nRMSE=n,alpha=a,n_MU=int(sp.shape[1]),MUs_cnt=float(np.ravel(s["MUs_cnt"])[0]),n_windows=int(emg.shape[0])))
    del d
with open(os.environ.get("OUT", os.path.join(PROJECT_DIR, "results", "summary", "rms_baseline", "rms_rows.jsonl")),"a") as fh:
    for o in out: fh.write(json.dumps(o)+"\n")
print(len(out),"rows")
