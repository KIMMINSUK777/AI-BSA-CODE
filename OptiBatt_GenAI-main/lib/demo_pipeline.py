"""End-to-end pipeline for the battery cold-plate demo.

The notebook only sets the input parameters (type, steps, guided, target); every
mechanical step — building the diffusion model and pressure surrogate, sampling and
filtering designs, and visualising them — lives here. Typical use:

    demo = Demo(ASSETS, DEVICE, CKPT_PATH, steps=250)
    demo.set_type('Type_C')
    designs = demo.generate(target=3, guided=True)
    demo.view(designs)
    demo.save(designs, OUT_DIR)
"""
from pathlib import Path
import json

import numpy as np
import torch as th
import matplotlib.pyplot as plt
from PIL import Image
from tqdm.auto import tqdm

from diffusion_min.script_util import model_and_diffusion_defaults, create_model_and_diffusion
from diffusion_min import gaussian_diffusion as gd
from surrogate_models import TemperatureUNet
import connectivity_filter as cf

MASK_NAMES = ['battery_cells', 'inlet', 'outlet', 'bolts', 'design_space']

# representative CFD sample supplying the surrogate's (dense) inlet/outlet per type
_PRESS = {'Type_A': 'A-30', 'Type_B': 'B-rmd-06', 'Type_C': 'C-C-15',
          'Type_D': 'D-C-14', 'Type_F': 'F-5'}

_SCALE, _WIN = 10.0, (500, 999)   # guidance strength and the t-window it acts in


def _trim_typeA_ports(inlet, outlet, max_w=6):
    # Type A's CFD ports are oversized; keep only the narrow boundary throat (as in the report).
    cols = np.where(inlet.any(0))[0]
    if len(cols) == 0:
        return inlet, outlet
    cutoff = cols.max()
    for c in cols:
        if inlet[:, c].sum() > max_w:
            cutoff = c - 1
            break
    inl = inlet.copy(); inl[:, cutoff + 1:] = 0
    out = outlet.copy(); out[:, cutoff + 1:] = 0
    return inl, out


def _dP(pred, inl, out):
    return (pred * inl).sum((1, 2, 3)) / inl.sum().clamp(min=1.) \
         - (pred * out).sum((1, 2, 3)) / out.sum().clamp(min=1.)


class Demo:
    def __init__(self, assets, device, ckpt_path, steps=250):
        self.assets = Path(assets)
        self.device = device
        self.steps = steps
        self.type = None

        # point the validity filter at the bundled assets
        cf.MASKS_DIR = self.assets / 'masks'
        cf.DESIGNS_DIR = self.assets / 'training_designs'
        cf._MASK_CACHE.clear(); cf._TRAIN_CACHE.clear()

        self._build_diffusion(ckpt_path)
        self._build_surrogate()

        # full-1000-step alphas so the guidance window t in [500,999] is valid at any `steps`
        acp = np.cumprod(1.0 - gd.get_named_beta_schedule('cosine', 1000))
        self._SR = th.tensor(np.sqrt(1.0 / acp), dtype=th.float32, device=device)
        self._SRm1 = th.tensor(np.sqrt(1.0 / acp - 1.0), dtype=th.float32, device=device)

    # ---- model loading -------------------------------------------------
    def _build_diffusion(self, ckpt_path):
        cfg = model_and_diffusion_defaults()
        cfg.update(dict(image_size=256, num_channels=128, num_res_blocks=2,
                        attention_resolutions='32,16,8', channel_mult='', num_heads=4,
                        learn_sigma=True, noise_schedule='cosine', use_scale_shift_norm=True))
        self.model, self.diffusion = create_model_and_diffusion(
            **dict(cfg, timestep_respacing=str(self.steps)))
        self.model.load_state_dict(th.load(ckpt_path, map_location='cpu'))
        self.model.to(self.device).eval()
        n = sum(p.numel() for p in self.model.parameters())
        print(f'diffusion model: {n:,} params, {self.steps} steps')

    def _build_surrogate(self):
        meta = json.loads((self.assets / 'surrogate' / 'best_meta.json').read_text())
        self.pressure_std = float(meta['pressure_std'])
        sd = th.load(self.assets / 'surrogate' / 'best_model.pt', map_location=self.device)
        sd = sd['model_state_dict'] if isinstance(sd, dict) and 'model_state_dict' in sd else sd
        self.surrogate = TemperatureUNet(
            in_channels=3, base_channels=int(sd['out_conv.weight'].shape[1]),
            out_channels=1, use_bn=any('running_mean' in k for k in sd))
        self.surrogate.load_state_dict(sd)
        self.surrogate.to(self.device).eval()
        print('pressure surrogate loaded')

    # ---- per-type setup ------------------------------------------------
    def set_type(self, type_name, preview=True):
        """Select a battery type: load its masks and the surrogate's inlet/outlet ports."""
        assert type_name in _PRESS, f'unknown type {type_name!r}'
        self.type = type_name
        self.masks = {n: np.load(self.assets / 'masks' / type_name / f'{n}.npy').astype(np.float32)
                      for n in MASK_NAMES}

        z = np.load(self.assets / 'pressure' / _PRESS[type_name] / 'coarse_xy_solution.npz')
        zi, zo = z['inlet_mask'].astype('float32'), z['outlet_mask'].astype('float32')
        if type_name == 'Type_A':
            zi, zo = _trim_typeA_ports(zi > 0.5, zo > 0.5)
            zi, zo = zi.astype('float32'), zo.astype('float32')
        self.inlet_t = th.from_numpy(zi).view(1, 1, 256, 256).to(self.device)
        self.outlet_t = th.from_numpy(zo).view(1, 1, 256, 256).to(self.device)

        if preview:
            fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
            for ax, n in zip(axes, MASK_NAMES):
                ax.imshow(self.masks[n], cmap='gray'); ax.set_title(n, fontsize=10); ax.axis('off')
            plt.suptitle(f'{type_name} masks', y=1.02); plt.show()

    # ---- guidance ------------------------------------------------------
    def _guidance(self, full_arr, t, **kw):
        ti = t.long()
        if not bool(((ti >= _WIN[0]) & (ti <= _WIN[1])).all()):
            return th.zeros_like(full_arr[:, 0:1])
        with th.enable_grad():
            x_in = full_arr.detach().requires_grad_(True)
            x_t, cons_in = x_in[:, 0:1], x_in[:, 1:6]
            eps = th.split(self.model(th.cat([x_t, cons_in], 1), t), x_t.shape[1], 1)[0]
            x0 = (self._SR[ti].view(-1, 1, 1, 1) * x_t
                  - self._SRm1[ti].view(-1, 1, 1, 1) * eps).clamp(-1, 1)
            d01 = th.flip((x0 + 1) * 0.5, dims=[-2])   # design->surrogate frame (vertical flip)
            s = _dP(self.surrogate(th.cat([d01, self.inlet_t, self.outlet_t], 1)),
                    self.inlet_t, self.outlet_t)
            g = th.autograd.grad(s.sum(), x_in)[0][:, 0:1]
        return -1.0 * g * _SCALE

    @staticmethod
    def _zero_cond(x, t, **kw):
        return th.zeros_like(x[:, 0:1])

    # ---- sampling ------------------------------------------------------
    def _sample_raw(self, n, guided):
        cons1 = np.stack([self.masks[k] for k in MASK_NAMES], 0).astype(np.float32)
        g = self._guidance if guided else None

        def _run(b):
            cons = th.from_numpy(cons1).unsqueeze(0).repeat(b, 1, 1, 1).to(self.device)
            empty = th.zeros(b, 0, 256, 256, device=self.device)
            dummy = th.zeros(b, 1, 256, 256, device=self.device)
            with th.no_grad():
                out = self.diffusion.p_sample_loop(
                    self.model, (b, 1, 256, 256), cons, empty, dummy,
                    clip_denoised=True, cond_fn_1=g,
                    cond_fn_2=(None if g is None else self._zero_cond),
                    model_kwargs={}, progress=True)
            arr = ((out[:, 0].cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            return (arr >= 128).astype(np.uint8) * 255

        # unguided batches; guided must run one at a time (its update path assumes batch size 1)
        return _run(n) if not guided else np.concatenate([_run(1) for _ in range(n)], 0)

    def generate(self, target, guided=True, batch=4, max_sampled=64):
        """Sample until `target` designs pass the validity filter; return them (K,256,256)."""
        assert self.type is not None, 'call set_type(...) first'
        self.guided = guided
        kept, kept_small, counts, n = [], [], {}, 0
        b0 = 1 if guided else batch
        bar = tqdm(total=target, desc=f'{self.type} valid designs', unit='design')
        while len(kept) < target and n < max_sampled:
            b = min(b0, max_sampled - n)
            new = cf.filter_incremental(self._sample_raw(b, guided), self.type, kept_small, counts)
            kept.extend(new); n += b
            bar.update(min(len(new), target - bar.n))
            bar.set_postfix(sampled=n)
        bar.close()
        arr = np.stack(kept[:target]) if kept else np.empty((0, 256, 256), np.uint8)
        mode = 'GUIDED' if guided else 'UNGUIDED'
        print(f'{mode}: kept {len(arr)}/{target} from {n} sampled', counts)
        if len(arr) < target:
            print(f'(only {len(arr)} found — raise max_sampled or lower target)')
        return arr

    # ---- visualisation / saving ---------------------------------------
    def predict_pressure(self, d):
        x = th.flip(th.from_numpy(d.astype('float32') / 255.).unsqueeze(1).to(self.device), dims=[-2])
        with th.no_grad():
            p = self.surrogate(th.cat([x, self.inlet_t.expand(len(x), 1, 256, 256),
                                       self.outlet_t.expand(len(x), 1, 256, 256)], 1))
        field = th.flip(p, dims=[-2]).squeeze(1).cpu().numpy() * self.pressure_std / 1e5
        dp = _dP(p, self.inlet_t, self.outlet_t).cpu().numpy() * self.pressure_std / 1e5
        return field, dp

    def view(self, designs, title=''):
        if len(designs) == 0:
            print('(nothing to show)'); return
        turbo = plt.get_cmap('turbo').copy(); turbo.set_bad('#eeeeee')
        inl = np.flipud(self.inlet_t.cpu().numpy()[0, 0])
        out = np.flipud(self.outlet_t.cpu().numpy()[0, 0])
        fields, dps = self.predict_pressure(designs)
        lays = designs == 255
        vals = np.concatenate([f[l] for f, l in zip(fields, lays) if l.any()] or [fields.ravel()])
        vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
        fig, axes = plt.subplots(2, len(designs), figsize=(3 * len(designs), 6.4), squeeze=False)
        im = None
        for c in range(len(designs)):
            a0 = axes[0, c]; a0.imshow(designs[c], cmap='gray', interpolation='nearest')
            a0.contour(self.masks['inlet'], levels=[0.5], colors=['#00d000'], linewidths=1.5)
            a0.contour(self.masks['outlet'], levels=[0.5], colors=['#ff2020'], linewidths=1.5)
            a0.contour(self.masks['battery_cells'], levels=[0.5], colors=['#3070ff'], linewidths=0.5)
            a0.axis('off')
            a1 = axes[1, c]
            im = a1.imshow(np.where(lays[c], fields[c], np.nan), cmap=turbo,
                           vmin=vmin, vmax=vmax, interpolation='nearest')
            a1.contour(lays[c].astype(float), levels=[0.5], colors=['black'], linewidths=0.4)
            a1.contour(inl, levels=[0.5], colors=['#00d000'], linewidths=1.0)
            a1.contour(out, levels=[0.5], colors=['#ff2020'], linewidths=1.0)
            a1.set_title(f'ΔP={dps[c]:.3f} bar', fontsize=9); a1.axis('off')
        fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.025, pad=0.02).set_label('pred pressure (bar)')
        mode = 'guided' if getattr(self, 'guided', True) else 'unguided'
        plt.suptitle(title or f'{self.type}: {mode} designs', y=1.0); plt.show()

    def save(self, designs, out_dir):
        out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
        for i, d in enumerate(designs):
            Image.fromarray(d, 'L').save(out / f'{self.type}_{i:03d}.png')
        np.savez_compressed(out / f'{self.type}_designs.npz', designs=designs)
        print(f'saved {len(designs)} to {out}')
        return out
