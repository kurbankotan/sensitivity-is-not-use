# -*- coding: utf-8 -*-
r"""Uygulamada kullanilan atif yontemleri, ayni kanal uzerinde.

Bir uygulamaci "model geometriyi kullaniyor mu" diye sorsa, muhtemelen
sunlardan birini calistirir:

    occlusion            AEV blogunu sifirla, tahmin ne kadar oynadi
    integrated gradients tahmini girdi oznitelik lerine dagit, AEV blogunun
                         payina bak
    gradient x input     en ucuz yaklasim, ayni amac

Hepsi EGITILMIS modelin girdisine bakar. Bu modul bunlari AEV blogu ile
ligand betimleyicileri arasinda boler ve her birinin geometriye bicitigi
payi dondurur. Karsilastirma noktasi yeniden egitilmis koldur: atif
yontemleri buyuk bir pay bildirirken yeniden egitim hicbir sey
kaybetmiyorsa, pay "kullanim" olarak okunamaz.

Taban nokta (baseline) secimi sonucu belirler ve bu modul bunu gostermek
icin IG'yi IKI tabanla hesaplar: butun ozniteliklerin sifiri, ve yalnizca
AEV blogunun sifirlanmis hali. Ikincisinde ligand sutunlarinda delta sifir
oldugu icin AEV payi her zaman 1.000 cikar; bu bir olcum degil, taban nokta
seciminin aritmetik sonucudur.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from arms import to_data_list
from featurize import AEV_SLICE, N_LIGAND_FEATS


def _masked(x, keep_aev: bool):
    y = x.clone()
    if not keep_aev:
        y[:, AEV_SLICE] = 0.0
    return y


def occlusion(model, loader, device):
    """AEV blogu sifirlandiginda tahmin ne kadar degisiyor (olcekli birimde)."""
    model.eval()
    d = []
    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            full = model(b).view(-1)
            x0 = b.x
            b.x = _masked(x0, keep_aev=False)
            off = model(b).view(-1)
            b.x = x0
            d.append((full - off).abs().cpu().numpy())
    return float(np.mean(np.concatenate(d)))


def integrated_gradients(model, loader, device, steps=32, baseline="zero"):
    """AEV blogu icin IG. Taban nokta secimi sonucu BELIRLER.

    baseline="zero"
        Taban nokta butun dugum ozniteliklerinin sifiri. Hem ligand
        betimleyicileri hem AEV blogu tabanda degistigi icin ikisi de atif
        alabilir; donen AEV payi GERCEK bir olcumdur.

    baseline="aev_zero"
        Taban nokta yalnizca AEV blogunun sifirlanmis hali. Ligand
        sutunlarinda delta tam olarak sifir oldugu icin o sutunlarin atifi
        TANIMI GEREGI sifirdir ve AEV payi her zaman 1.000 cikar. Bu bir
        olcum degil, taban nokta seciminin aritmetik sonucudur. Makalenin
        tezinin canli ornegi oldugu icin raporda tutuluyor, ama "model
        geometriyi %100 kullaniyor" diye OKUNAMAZ.
    """
    model.eval()
    shares, sums = [], []
    for b in loader:
        b = b.to(device)
        x_full = b.x
        x_base = (torch.zeros_like(x_full) if baseline == "zero"
                  else _masked(x_full, keep_aev=False))
        delta = x_full - x_base
        total = torch.zeros_like(x_full)
        for k in range(steps):
            a = (k + 0.5) / steps
            xi = (x_base + a * delta).detach().requires_grad_(True)
            b.x = xi
            out = model(b).sum()
            g, = torch.autograd.grad(out, xi)
            total = total + g.detach()
        b.x = x_full
        attr = (total / steps) * delta
        aev = attr[:, AEV_SLICE].abs().sum().item()
        lig = attr[:, :N_LIGAND_FEATS].abs().sum().item()
        shares.append(aev / max(aev + lig, 1e-12))
        sums.append(attr[:, AEV_SLICE].sum().item())
    return {"aev_share": float(np.mean(shares)),
            "aev_signed_sum": float(np.mean(sums))}


def grad_x_input(model, loader, device):
    """En ucuz atif: gradyan x girdi, AEV blogunun mutlak payi."""
    model.eval()
    shares = []
    for b in loader:
        b = b.to(device)
        xi = b.x.detach().requires_grad_(True)
        b.x = xi
        out = model(b).sum()
        g, = torch.autograd.grad(out, xi)
        attr = (g.detach() * xi.detach()).abs()
        aev = attr[:, AEV_SLICE].sum().item()
        lig = attr[:, :N_LIGAND_FEATS].sum().item()
        shares.append(aev / max(aev + lig, 1e-12))
    return float(np.mean(shares))


def run(out_dir, graphs, labels, ids, device, seeds=(0, 1, 2, 3, 4),
        batch_size=64, ig_steps=32):
    from probe import load_checkpoint
    data = to_data_list(graphs, labels, ids)
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    rows = {}
    for s in seeds:
        ck = os.path.join(out_dir, f"full_s{s}.pt")
        if not os.path.exists(ck):
            continue
        m, _, ys = load_checkpoint(ck, device)
        ig0 = integrated_gradients(m, loader, device, steps=ig_steps,
                                   baseline="zero")
        ig1 = integrated_gradients(m, loader, device, steps=ig_steps,
                                   baseline="aev_zero")
        rows[s] = {"occlusion_pK": occlusion(m, loader, device) * ys,
                   "ig_aev_share_zero": ig0["aev_share"],
                   "ig_aev_share_aevzero": ig1["aev_share"],
                   "gxi_aev_share": grad_x_input(m, loader, device)}
        print(f"[atif] seed {s}: " + json.dumps(rows[s]))
    json.dump(rows, open(os.path.join(out_dir, "attribution.json"), "w"), indent=1)
    return rows
