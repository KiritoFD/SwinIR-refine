from pathlib import Path
import numpy as np
from PIL import Image
from diffusion.metrics import official_pair_metrics
root=Path('/home/ds/realsr/experiments')
dirs={k:root/f'visual_all_{k}'/'sr' for k in ('dit','mamba','wavesr')}
records=[]
for p in sorted(dirs['dit'].glob('*.png')):
    name=p.name
    hr=np.asarray(Image.open(root/'visual_all_dit'/'hr'/name).convert('RGB'))
    imgs={k:np.asarray(Image.open(dirs[k]/name).convert('RGB')) for k in dirs}
    scores={k:official_pair_metrics(v,hr)['psnr_y'] for k,v in imgs.items()}
    # ROI where WaveSR improves most over Mamba in absolute RGB error.
    best=(-1,None)
    for y in range(0,hr.shape[0]-160,32):
      for x in range(0,hr.shape[1]-160,32):
        sl=np.s_[y:y+160,x:x+160]
        gain=np.abs(imgs['mamba'][sl].astype(np.float32)-hr[sl]).mean()-np.abs(imgs['wavesr'][sl].astype(np.float32)-hr[sl]).mean()
        if gain>best[0]: best=(gain,(x,y))
    records.append((scores['wavesr']-scores['mamba'],scores['wavesr']-scores['dit'],name,scores,best))
print('n=',len(records),'wins_wave_vs_dit=',sum(r[3]['wavesr']>r[3]['dit'] for r in records),'wins_wave_vs_mamba=',sum(r[3]['wavesr']>r[3]['mamba'] for r in records))
for r in sorted(records,reverse=True)[:15]: print(f'{r[2]} gapM={r[0]:.2f} gapD={r[1]:.2f} scores='+str({k:round(v,2) for k,v in r[3].items()})+' roi_gain='+str(round(r[4][0],2))+' roi='+str(r[4][1]))
