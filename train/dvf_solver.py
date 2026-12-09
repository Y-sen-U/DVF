#!/usr/bin/env python3
"""DVF solver: zero-shot adaptation of a pretrained pansharpening model.

Each test sample is optimized in two stages:
  1. Initialization: fit the modulation network f_Theta on the HR grid (Eq. 15).
  2. T alternating iterations:
       image step   - one gradient step on X with W_t fixed (Eqs. 17-18)
       network step - one Adam step on Theta and the spectral response S (Eq. 19)
"""

import argparse
import logging
import os
import random
import sys
import time
from os.path import join

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nF
from scipy.io import loadmat, savemat
from torch.optim import SGD, Adam

_HERE = os.path.dirname(os.path.abspath(__file__))
for _cand in (join(_HERE, 'src'), join(_HERE, os.pardir, 'src')):
    if os.path.isdir(_cand) and _cand not in sys.path:
        sys.path.insert(0, _cand)

from model import NewNet  # noqa: E402
from psutils import genMTF, imresize, my_psnr  # noqa: E402

RATIO = 4
N_BANDS = {'WV2': 8, 'WV3': 8, 'QB': 4, 'GF2': 4}
MAX_VALUE = {'WV2': 2047.0, 'WV3': 2047.0, 'QB': 2047.0, 'GF2': 1023.0}
# Defaults follow the paper: lambda_1 (spatial), lambda_2 (DDMP), beta (network lr).
LAM_SPAT_DEFAULT = {'WV2': 1e-3, 'WV3': 1e-3, 'QB': 2e-3, 'GF2': 2e-3}
BETA_DEFAULT = {'reduce': 5e-4, 'full': 1e-3}


class Param(nn.Module):
    """The image X as an optimization variable."""

    def __init__(self, data):
        super().__init__()
        self.X = nn.Parameter(data.clone())

    def forward(self):
        return self.X


class SpectralResponse(nn.Module):
    """PAN estimate P~ = X x_3 S with a learnable row vector S (1 x C)."""

    def __init__(self, nbands):
        super().__init__()
        self.S = nn.Parameter(torch.randn(1, nbands))

    def forward(self, x, detach_S=False):
        S = self.S.detach() if detach_S else self.S
        return torch.einsum('bchw,c->bhw', x, S[0]).unsqueeze(1)


def mypadRepli(x, pd):
    s1, s2, s3, s4 = x.shape
    y = torch.zeros((s1, s2, s3 + 2 * pd, s4 + 2 * pd), device=x.device, dtype=x.dtype)
    y[:, :, :pd, :pd] = x[:, :, :1, :1]
    y[:, :, :pd, pd:pd + s4] = x[:, :, :1, :]
    y[:, :, :pd, pd + s4:] = x[:, :, :1, -1:]
    y[:, :, pd:pd + s3, :pd] = x[:, :, :, :1]
    y[:, :, pd:pd + s3, pd:pd + s4] = x
    y[:, :, pd:pd + s3, pd + s4:] = x[:, :, :, -1:]
    y[:, :, pd + s3:, :pd] = x[:, :, -1:, :1]
    y[:, :, pd + s3:, pd:pd + s4] = x[:, :, -1:, :]
    y[:, :, pd + s3:, pd + s4:] = x[:, :, -1:, -1:]
    return y


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def objective(X, W, P_tilde, lrms, pan, Xnet, blur, down, lam_spat, lam_ddmp):
    """Loss of Eqs. (16)-(17): spectral fidelity + spatial fidelity + DDMP term."""
    l_rec = ((down(blur(X)) - lrms) ** 2).sum()
    l_spat = ((P_tilde - pan) ** 2).sum()
    l_ddmp = ((X - W * Xnet) ** 2).sum()
    return l_rec + lam_spat * l_spat + lam_ddmp * l_ddmp, (l_rec, l_spat, l_ddmp)


def run_one_sample(args, C, lrms, pan, lrms_up, Xnet, blur, down, psnr_fn, logger):
    wnet = NewNet(C).to(args.device)
    sresp = SpectralResponse(C).to(args.device)
    params = list(wnet.parameters()) + list(sresp.parameters())

    # Stage 1: initialization (Eq. 15); S is not part of this loss and keeps its random init.
    opt = Adam(params, lr=args.init_lr)
    for i in range(args.init_epochs):
        _, W = wnet(Xnet, pan)
        loss = torch.norm(lrms_up - W * blur(Xnet))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (i + 1) % 1000 == 0:
            logger.info(f'  init {i + 1}/{args.init_epochs}  loss {loss.item():.3e}')

    # Stage 2: alternating updates; Adam state from the initialization is not carried over.
    opt = Adam(params, lr=args.optw_lr)
    Xopt = Param(Xnet.clone()).to(args.device)
    optX = SGD(Xopt.parameters(), lr=args.optX_lr)

    for i in range(args.train_epochs):
        # Image step: W_t is fixed, S_t is fixed, P~ = X x_3 S_t is differentiated with X.
        X = Xopt()
        with torch.no_grad():
            W = wnet(X, pan)[1]
        loss, _ = objective(X, W, sresp(X, detach_S=True), lrms, pan, Xnet, blur, down,
                            args.lam_spat, args.lam_ddmp)
        optX.zero_grad(set_to_none=True)
        loss.backward()
        optX.step()

        # Network step: X is fixed; Theta and S are updated together.
        X = Xopt().detach()
        W = wnet(X, pan)[1]
        loss, (l_rec, l_spat, l_ddmp) = objective(X, W, sresp(X), lrms, pan, Xnet, blur, down,
                                                  args.lam_spat, args.lam_ddmp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if (i + 1) % args.log_every == 0 or i == args.train_epochs - 1:
            msg = (f'  iter {i + 1}/{args.train_epochs}  rec {l_rec.item():.3e}  '
                   f'spat {l_spat.item():.3e}  ddmp {l_ddmp.item():.3e}')
            if psnr_fn and args.eval_every > 0 and (i + 1) % args.eval_every == 0:
                X_np = Xopt().detach().squeeze(0).permute(1, 2, 0).cpu().numpy()
                msg += f'  PSNR {psnr_fn(X_np):.3f}'
            logger.info(msg)

    # The last iterate is returned; reference PSNR is logged for monitoring only.
    return Xopt().detach().squeeze(0).permute(1, 2, 0).cpu().numpy()


def selftest():
    """Check that the spatial term sends a gradient to X, matching the analytic one."""
    torch.manual_seed(0)
    C, H, W = 4, 32, 32
    X0 = torch.rand(1, C, H, W)
    P = torch.rand(1, 1, H, W)
    sresp = SpectralResponse(C)
    X = X0.clone().requires_grad_(True)
    (sresp(X) - P).pow(2).sum().backward()
    g = X.grad
    S = sresp.S.detach()[0]
    resid = torch.einsum('bchw,c->bhw', X0, S).unsqueeze(1) - P
    g_ref = 2 * resid * S.view(1, C, 1, 1)
    err = (g - g_ref).abs().max().item()
    ok = g.norm().item() > 0 and err < 1e-4
    print(f'|grad| = {g.norm().item():.3e}, max error vs analytic gradient = {err:.3e}')
    print('selftest ' + ('passed' if ok else 'FAILED'))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description='DVF solver')
    ap.add_argument('--selftest', action='store_true', help='run the gradient check and exit')
    ap.add_argument('--mode', default='reduce', choices=['reduce', 'full'])
    ap.add_argument('--config', default=None, help='YAML file; scalar keys override defaults')
    ap.add_argument('--sensor', default='WV3', choices=list(N_BANDS))
    ap.add_argument('--lam_spat', type=float, default=None,
                    help='lambda_1, spatial fidelity weight (default 1e-3; 2e-3 for QB/GF2)')
    ap.add_argument('--lam_ddmp', type=float, default=0.1, help='lambda_2, DDMP weight')
    ap.add_argument('--init_epochs', type=int, default=6000, help='Adam steps in the initialization stage')
    ap.add_argument('--train_epochs', type=int, default=3000, help='T, number of alternating iterations')
    ap.add_argument('--init_lr', type=float, default=5e-4, help='Adam lr in the initialization stage')
    ap.add_argument('--optw_lr', type=float, default=None,
                    help='beta, Adam lr in the alternating stage (default 5e-4 reduced / 1e-3 full)')
    ap.add_argument('--optX_lr', type=float, default=0.5, help='alpha, step size of the image update')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--init_model', default=None,
                    help='name of the pretrained model folder (default DCFNet reduced / ADWM full)')
    ap.add_argument('--work_dir', default='./outputs/dvf')
    ap.add_argument('--data_dir', default='./Data/ori_data')
    ap.add_argument('--xnet_dir', default='./Data/xnet_data')
    ap.add_argument('--limit', type=int, default=20, help='number of test samples to process')
    ap.add_argument('--tag', default='run')
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--eval_every', type=int, default=500, help='PSNR logging interval (0 disables)')
    args = ap.parse_args()

    if args.selftest:
        sys.exit(selftest())

    if args.config:
        import yaml
        # Command-line options take precedence over the config file.
        given = {a.split('=')[0].lstrip('-').replace('-', '_') for a in sys.argv[1:] if a.startswith('--')}
        with open(args.config, 'r') as f:
            for k, v in yaml.safe_load(f).items():
                if hasattr(args, k) and k not in given and not isinstance(v, (dict, list)):
                    setattr(args, k, v)

    if args.lam_spat is None:
        args.lam_spat = LAM_SPAT_DEFAULT[args.sensor]
    if args.optw_lr is None:
        args.optw_lr = BETA_DEFAULT[args.mode]
    if args.init_model is None:
        args.init_model = 'DCFNet' if args.mode == 'reduce' else 'ADWM'
    args.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    C = N_BANDS[args.sensor]
    maxv = MAX_VALUE[args.sensor]
    set_seed(args.seed)

    stamp = time.strftime('%Y%m%d_%H%M%S')
    work_dir = (f"{args.work_dir}_{args.mode}_{args.sensor}_{args.tag}_"
                f"spat{args.lam_spat:g}_ddmp{args.lam_ddmp:g}_{stamp}")
    out_dir = join(work_dir, 'results')
    os.makedirs(out_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s',
                        handlers=[logging.FileHandler(join(work_dir, 'train.log')),
                                  logging.StreamHandler()])
    logger = logging.getLogger('dvf')

    # Degradation model: MTF blur followed by downsampling.
    h = torch.from_numpy(np.float32(genMTF(RATIO, args.sensor, C))).permute(2, 0, 1).unsqueeze(1).to(args.device)
    pd = int((h.shape[-1] - 1) / 2)

    def blur(x):
        return nF.conv2d(mypadRepli(x, pd), h, groups=C)

    def down(x):
        return x[:, :, 2::RATIO, 2::RATIO]

    fname = (f'test_{args.sensor.lower()}_multiExm1.h5' if args.mode == 'reduce'
             else f'test_{args.sensor.lower()}_OrigScale_multiExm1.h5')
    with h5py.File(join(args.data_dir, fname), 'r') as f:
        ms = np.float32(f['ms'][...] / maxv)
        pan = np.float32(f['pan'][...] / maxv)
        gt = np.float32(f['gt'][...] / maxv) if (args.mode == 'reduce' and 'gt' in f) else None

    n = min(args.limit, ms.shape[0])
    logger.info(f'{args.mode} | {args.sensor} | {n} samples | {args.device} | '
                f'lam_spat={args.lam_spat:g} lam_ddmp={args.lam_ddmp:g} '
                f'init_lr={args.init_lr:g} beta={args.optw_lr:g} alpha={args.optX_lr:g}')

    psnrs, xnet_psnrs, times = [], [], []
    for d in range(n):
        t0 = time.time()
        lrms = torch.from_numpy(ms[d]).unsqueeze(0).to(args.device)
        pan_d = torch.from_numpy(pan[d]).unsqueeze(0).to(args.device)
        lrms_up = torch.from_numpy(np.float32(
            imresize(ms[d].transpose(1, 2, 0), scalar_scale=RATIO, method='bicubic'))
        ).permute(2, 0, 1).unsqueeze(0).to(args.device)

        xnet_path = join(args.xnet_dir, f'{args.sensor.lower()}_{args.mode}', args.init_model,
                         'results', f'output_mulExm_{d}.mat')
        sr = np.float32(loadmat(xnet_path)['sr'] / maxv)
        Xnet = torch.from_numpy(sr).permute(2, 0, 1).unsqueeze(0).to(args.device)

        if gt is not None:
            xnet_psnrs.append(my_psnr(sr, gt[d].transpose(1, 2, 0)))
            psnr_fn = lambda x: my_psnr(x, gt[d].transpose(1, 2, 0))  # noqa: E731
        else:
            psnr_fn = None

        logger.info(f'---- sample {d + 1}/{n} ----')
        X_final = run_one_sample(args, C, lrms, pan_d, lrms_up, Xnet, blur, down, psnr_fn, logger)
        if gt is not None:
            psnrs.append(my_psnr(X_final, gt[d].transpose(1, 2, 0)))
            logger.info(f'  PSNR {psnrs[-1]:.3f} (Xnet {xnet_psnrs[-1]:.3f})')
        savemat(join(out_dir, f'output_mulExm_{d}.mat'), {'sr': X_final * maxv})
        times.append(time.time() - t0)

    logger.info('=' * 60)
    if psnrs:
        logger.info(f'mean PSNR {np.mean(psnrs):.3f} | Xnet {np.mean(xnet_psnrs):.3f}')
    logger.info(f'mean time {np.mean(times):.1f}s | results in {out_dir}')
    logger.info('=' * 60)


if __name__ == '__main__':
    main()
