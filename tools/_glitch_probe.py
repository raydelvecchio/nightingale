import sys, numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt
# skips, clicks and clipping: things a listener calls "static", "skipping", "peaking"
for p in sys.argv[1:]:
    x, sr = sf.read(p); m = x.mean(1) if x.ndim > 1 else x
    pk = np.abs(x).max(); flat = int((np.abs(m) > pk*.985).sum())
    # clicks: a sample-to-sample jump far above what the surrounding 5 ms does
    d = np.abs(np.diff(m)); w = int(.005*sr); loc = np.sqrt(np.convolve(d*d, np.ones(w)/w, 'same')) + 1e-7; cl = np.flatnonzero((d > 8*loc) & (d > .02))
    cl = cl[np.insert(np.diff(cl) > sr*.01, 0, True)] if len(cl) else cl
    # dropouts: level falls more than 25 dB for 5-60 ms inside sung sound and comes straight back
    h = int(.005*sr); e = 10*np.log10(np.array([np.mean(m[i:i+h]**2) for i in range(0, len(m)-h, h)])+1e-12); drops = []
    i = 2
    while i < len(e)-14:
        if e[i-2:i].min() > e.max()-25 and e[i] < e[i-1]-25:
            j = i
            while j < min(len(e), i+12) and e[j] < e[i-1]-18: j += 1
            if j < i+12 and j < len(e)-1 and e[j:j+2].min() > e[i-1]-10: drops.append(round(i*h/sr, 2))
            i = j
        i += 1
    # hiss riding on the voice: 9-16 kHz against 1-4 kHz in loud frames
    def band(lo, hi): y = sosfilt(butter(4, [lo, hi], 'band', fs=sr, output='sos'), m); return np.array([np.mean(y[k:k+h*4]**2) for k in range(0, len(y)-h*4, h*4)])
    a, b = band(1000, 4000), band(9000, 16000); L = a > a.max()*.05
    print(f"{p.split('/')[-1][:52]:52s} peak {20*np.log10(pk):5.1f} dB, {flat:4d} samples at the ceiling | clicks {len(cl):3d} {[round(c/sr,2) for c in cl[:6]]} | dropouts {len(drops)} {drops[:6]} | highs vs voice {10*np.log10(np.median(b[L]/a[L])+1e-12):5.1f} dB")
