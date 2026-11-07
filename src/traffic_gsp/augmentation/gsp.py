"""Day-level graph-aware augmentation and in-sample GSP screening.

Adapted from optional augmented-GSP-DRIVE-RESUMABLE notebook. Methods
operate on all sensors jointly, fitted to supplied *training* days only.
GSP ranges are descriptive/heuristic, not a physical-realism guarantee.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d

METHODS = ('block_bootstrap','safe_shuffle','graph_gaussian','magnitude_warp',
           'window_warp','pca_day','hybrid', 'original', 'legacy_reverse',
           'legacy_noise','legacy_reverse_noise','legacy_chunk_shuffle')

@dataclass
class AugmentConfig:
    steps_per_day: int = 288
    graph_k: int = 6
    block_steps: int = 96
    block_overlap: int = 12
    block_jitter: int = 3
    shuffle_band: int = 48
    shuffle_chunk: int = 12
    noise_rho: float = 0.5
    noise_scale: float = 0.10
    mag_strength: float = 0.13
    graph_heat: float = 4.0
    window_gamma_range: tuple[float,float] = (0.72,1.38)
    window_length_range: tuple[int,int] = (36,84)
    pca_components: int = 10
    pca_score_scale: float = 0.90
    strict_gsp: bool = False
    gsp_tolerance_scale: float = 1.0
    max_attempts: int = 25
    seed: int = 2026

class DayAugmenter:
    def __init__(self, training_stream: np.ndarray, distances: np.ndarray,
                 speeds_mean: float, speeds_std: float, cfg: AugmentConfig | None = None):
        self.cfg = cfg or AugmentConfig()
        c = self.cfg
        x = np.asarray(training_stream, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] < 2:
            raise ValueError('training_stream expected [T,N]')
        self.n = x.shape[1]
        self.steps = c.steps_per_day
        usable = (len(x) // self.steps) * self.steps
        if usable < 2 * self.steps:
            raise ValueError('At least two complete training days required')
        self.real_days = x[:usable].reshape(-1,self.steps,self.n).astype(float)
        if not (1 <= c.graph_k < self.n):
            raise ValueError(f'graph_k must be in [1,{self.n-1}]')
        if not (0 < c.block_overlap < c.block_steps <= self.steps):
            raise ValueError('Invalid block_steps/block_overlap')
        if c.shuffle_band % c.shuffle_chunk:
            raise ValueError('shuffle_band must be divisible by shuffle_chunk')
        if not (0 <= c.noise_rho < 1):
            raise ValueError('noise_rho must be in [0,1)')
        if c.window_length_range[1] >= self.steps:
            raise ValueError('Window max length must be < steps_per_day')
        self.profile = gaussian_filter1d(self.real_days.mean(axis=0), sigma=2,axis=0,mode='wrap')
        self.R = self.real_days - self.profile
        self.freeflow = np.quantile(self.real_days,0.95,axis=(0,1))
        self.residual_sd = max(float(self.R.std()),1e-8)
        self.minimum = (0-float(speeds_mean))/float(speeds_std)
        self.maximum = self.real_days.max(axis=(0,1)) + 0.2*self.residual_sd
        self._fit_graph(distances)
        self._fit_pca()
        rows = [self.graph_features(day) for day in self.real_days]
        names = list(rows[0])
        self.metric_names = names
        array = np.asarray([[row[k] for k in names] for row in rows])
        low = np.quantile(array,0.05,axis=0)
        high = np.quantile(array,0.95,axis=0)
        iqr = np.quantile(array,0.75,axis=0)-np.quantile(array,0.25,axis=0)
        med = np.abs(np.median(array,axis=0))
        floor_map = {
          'normalized_laplacian_energy':.10*max(med[0],0.1),
          'edge_abs_difference':.20*max(med[1],0.02),
          'temporal_abs_change':.20*max(med[2],0.02),
          'neighbor_correlation':.10,'neighbor_lag1_correlation':.10,
          'gft_low':.04,'gft_mid':.04,'gft_high':.04,
        }
        floors=np.asarray([floor_map[k] for k in names])
        margin = np.maximum(.5*np.maximum(iqr,0),floors) * c.gsp_tolerance_scale
        self.lower,self.upper=low-margin,high+margin

    def _fit_graph(self, distances):
        d = np.asarray(distances,dtype=float)
        if d.shape != (self.n,self.n):
            raise ValueError('Distance matrix shape mismatch')
        f = np.isfinite(d) & (d > 0)
        both = f & f.T
        D = np.full_like(d,np.inf)
        D[both] = (d[both]+d.T[both])/2
        D[f & ~f.T] = d[f & ~f.T]
        D[~f & f.T] = d.T[~f & f.T]
        np.fill_diagonal(D,np.inf)
        finite = np.isfinite(D)
        if not finite.any():
            raise ValueError('Distance graph has no positive finite edge')
        neighbors = np.argsort(D,axis=1)[:,:self.cfg.graph_k]
        mask = np.zeros_like(f,dtype=bool)
        mask[np.arange(self.n)[:,None], neighbors] = np.isfinite(np.take_along_axis(D,neighbors,axis=1))
        mask |= mask.T
        scale = max(float(np.median(D[finite])),1e-8)
        W = np.zeros_like(D)
        W[mask] = np.exp(-.5*(D[mask]/scale)**2)
        W = np.maximum(W,W.T)
        np.fill_diagonal(W,0)
        self.W = W
        self.lam,self.U = np.linalg.eigh(np.diag(W.sum(axis=1))-W)
        self.edge_i,self.edge_j=np.where(np.triu(W,k=1)>0)
        if len(self.edge_i)==0:
            raise ValueError('GSP graph has no usable edge')
        self.bands=np.array_split(np.arange(self.n),3)
        innov=np.diff(self.R,axis=1).reshape(-1,self.n)
        self.modal_var=np.maximum((innov@self.U).var(axis=0),1e-10)

    def _fit_pca(self):
        flat=self.R.reshape(len(self.R),-1)
        self.flat_mean=flat.mean(axis=0)
        centered=flat-self.flat_mean
        gram=(centered@centered.T)/max(len(flat)-1,1)
        eigen,v=np.linalg.eigh(gram)
        keep=[k for k in np.argsort(eigen)[::-1] if eigen[k]>1e-10][:self.cfg.pca_components]
        self.pca_sd=np.sqrt(eigen[keep]); self.pca_basis=(v[:,keep].T@centered)/(np.sqrt(len(flat)-1)*self.pca_sd[:,None]) if keep else None

    def _random_real_day(self, rng):
        return self.real_days[int(rng.integers(len(self.real_days)))].copy()

    def block_bootstrap(self,rng):
        c=self.cfg
        sampled=np.zeros((self.steps,self.n)); weights=np.zeros((self.steps,1))
        for start in range(0,self.steps,c.block_steps-c.block_overlap):
            length=min(c.block_steps,self.steps-start)
            donor=int(rng.integers(len(self.R)))
            jitter=int(rng.integers(-c.block_jitter,c.block_jitter+1))
            source=int(np.clip(start+jitter,0,self.steps-length))
            w=np.ones(length)
            fade=min(c.block_overlap,length)
            if start>0:w[:fade]*=np.linspace(0,1,fade)
            if start+length<self.steps:w[-fade:]*=np.linspace(1,0,fade)
            sampled[start:start+length]+=self.R[donor,source:source+length]*w[:,None]
            weights[start:start+length]+=w[:,None]
        return self.profile+sampled/np.maximum(weights,1e-9)

    def safe_shuffle(self,rng):
        c=self.cfg
        r=self.R[int(rng.integers(len(self.R)))].copy()
        for start in range(0,self.steps,c.shuffle_band):
            end=min(start+c.shuffle_band,self.steps)
            k=(end-start)//c.shuffle_chunk
            if k<2:continue
            width=k*c.shuffle_chunk
            chunks=r[start:start+width].reshape(k,c.shuffle_chunk,self.n).copy()
            r[start:start+width]=chunks[rng.permutation(k)].reshape(width,self.n)
        smoothed=gaussian_filter1d(r,sigma=1,axis=0,mode='nearest')
        return self.profile+.9*r+.1*smoothed

    def graph_noise(self,rng):
        c=self.cfg
        eta=rng.normal(size=(self.steps,self.n))*np.sqrt(self.modal_var)[None,:]
        z=np.empty_like(eta);z[0]=eta[0]
        for t in range(1,self.steps):
            z[t]=c.noise_rho*z[t-1]+np.sqrt(1-c.noise_rho**2)*eta[t]
        noise=z@self.U.T
        return c.noise_scale*self.residual_sd*noise/max(float(noise.std()),1e-8)

    def magnitude_warp(self,day,rng):
        z=rng.normal(size=(self.steps,self.n))
        graph_filter=np.exp(-self.cfg.graph_heat*np.maximum(self.lam,0)/max(float(self.lam.max()),1e-8))
        field=gaussian_filter1d(((z@self.U)*graph_filter[None,:])@self.U.T,sigma=10,axis=0,mode='nearest')
        field=np.tanh(field/max(float(field.std()),1e-8))
        deficit=np.maximum(self.freeflow[None,:]-day,0)
        return day-self.cfg.mag_strength*field*deficit

    def window_warp(self,day,rng):
        c=self.cfg
        residual=np.asarray(day).copy()-self.profile
        length=int(rng.integers(c.window_length_range[0],c.window_length_range[1]+1))
        start=int(rng.integers(0,self.steps-length+1))
        gamma=float(rng.uniform(*c.window_gamma_range))
        positions=np.linspace(0,1,length)**gamma*(length-1)
        left=np.floor(positions).astype(int)
        right=np.minimum(left+1,length-1)
        alpha=(positions-left)[:,None]
        old=residual[start:start+length].copy()
        warped=(1-alpha)*old[left]+alpha*old[right]
        fade=min(8,length//4)
        taper=np.ones(length)
        if fade>1:
            taper[:fade]=np.linspace(0,1,fade)
            taper[-fade:]=np.linspace(1,0,fade)
        residual[start:start+length]=old+taper[:,None]*(warped-old)
        return self.profile+residual

    def pca_day(self,rng):
        if self.pca_basis is None:
            raise RuntimeError('Insufficient distinct training days for PCA')
        scores=rng.standard_normal(len(self.pca_sd))*self.pca_sd*self.cfg.pca_score_scale
        return self.profile+(self.flat_mean+scores@self.pca_basis).reshape(self.steps,self.n)

    def _candidate(self,method,rng):
        if method=='block_bootstrap':return self.block_bootstrap(rng)
        if method=='safe_shuffle':return self.safe_shuffle(rng)
        if method=='graph_gaussian':return self._random_real_day(rng)+self.graph_noise(rng)
        if method=='magnitude_warp':return self.magnitude_warp(self._random_real_day(rng),rng)
        if method=='window_warp':return self.window_warp(self._random_real_day(rng),rng)
        if method=='pca_day':return self.pca_day(rng)
        if method=='hybrid':return self.window_warp(self.magnitude_warp(self.block_bootstrap(rng),rng),rng)+.5*self.graph_noise(rng)
        if method=='original':return self._random_real_day(rng)
        if method=='legacy_reverse':return self._random_real_day(rng)[::-1]
        if method=='legacy_noise':return self._random_real_day(rng)+rng.normal(0,.05,(self.steps,self.n))
        if method=='legacy_reverse_noise':return self._random_real_day(rng)[::-1]+rng.normal(0,.05,(self.steps,self.n))
        if method=='legacy_chunk_shuffle':
            # Legacy chunk permutation operates on full multi-day stream in original notebook;
            # this is a day-level approximation, intentionally labeled separately.
            chunk=max(1,self.steps//4)
            parts=[p for p in np.array_split(self._random_real_day(rng),max(1,self.steps//chunk))]
            return np.concatenate([parts[i] for i in rng.permutation(len(parts))])
        raise ValueError(f'Unknown method: {method}. Available: {METHODS}')

    def graph_features(self,day):
        day=np.asarray(day,dtype=float)
        if day.shape != (self.steps,self.n):raise ValueError('Invalid day shape')
        r=day-self.profile
        powers=np.mean((r@self.U)**2,axis=0)
        total=max(float(powers.sum()),1e-10)
        centered=r-r.mean(axis=0)
        z=centered/np.maximum(centered.std(axis=0),1e-6)
        result={
            'normalized_laplacian_energy':float(self.lam@powers/total),
            'edge_abs_difference':float(np.mean(np.abs(day[:,self.edge_i]-day[:,self.edge_j]))),
            'temporal_abs_change':float(np.mean(np.abs(np.diff(day,axis=0)))),
            'neighbor_correlation':float(np.mean(z[:,self.edge_i]*z[:,self.edge_j])),
            'neighbor_lag1_correlation':float(.5*(np.mean(z[:-1,self.edge_i]*z[1:,self.edge_j])+np.mean(z[1:,self.edge_i]*z[:-1,self.edge_j]))),
        }
        for name,band in zip(('low','mid','high'),self.bands):
            result['gft_'+name]=float(powers[band].sum()/total)
        return result

    def gsp_check(self,day):
        metrics=self.graph_features(day)
        values=np.array([metrics[n] for n in self.metric_names])
        return bool(np.all((values>=self.lower)&(values<=self.upper))),metrics

    def generate(self,method: str, days: int, epoch: int = 1):
        if method not in METHODS:raise ValueError(f'Unknown method {method}')
        if days<1:raise ValueError('days must be positive')
        rng=np.random.default_rng(self.cfg.seed+1009*epoch)
        out,log=[],[]
        for day_id in range(days):
            for attempt in range(1,self.cfg.max_attempts+1):
                candidate=np.asarray(self._candidate(method,rng),dtype=float)
                if candidate.shape!=(self.steps,self.n) or not np.isfinite(candidate).all():
                    raise ValueError(f'Augmenter {method} returned invalid shape/non-finite values')
                clipped_fraction=float(np.mean((candidate<self.minimum)|(candidate>self.maximum)))
                candidate=np.clip(candidate,self.minimum,self.maximum).astype(np.float32)
                passed,metrics=self.gsp_check(candidate)
                if passed or not self.cfg.strict_gsp:
                    out.append(candidate)
                    log.append({'epoch':epoch,'method':method,'day':day_id,'attempt':attempt,
                                'gsp_pass':passed,'clipped_fraction':clipped_fraction,**metrics})
                    break
            else:
                raise RuntimeError(f'No GSP-accepted day after {self.cfg.max_attempts} attempts')
        return np.stack(out),log
