import pandas as pd, numpy as np, sys
def metrics(path):
    d=pd.read_csv(path)
    b,c=d.smooth_cst_bss.values,d.smooth_cst_cnn.values
    r=np.corrcoef(b,c)[0,1]; nr=np.sqrt(np.mean((c-b)**2))/b.max()
    y=d.RAW_CST_LABEL.values.astype(int); p=d.CNN_OUTPUT_CST.values.astype(int)
    tp=np.minimum(y,p).sum(); fp=(p-np.minimum(y,p)).sum(); fn=(y-np.minimum(y,p)).sum()
    f1=2*tp/(2*tp+fp+fn); acc=1-(np.abs(y-p).sum())/(4*len(y))
    return r,nr,f1,acc
if __name__=='__main__':
    for p in sys.argv[1:]: print(p.split('/')[-1], ['%.6f'%v for v in metrics(p)])
