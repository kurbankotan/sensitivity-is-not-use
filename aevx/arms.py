# -*- coding: utf-8 -*-
r"""AEV-PLIG kollarini esli tohumlarla egitir.

Kollar
------
    full      degistirilmemis kompleks
    far       protein radyal kesmenin otesinde (geometri yok)
    mismatch  ligand baska bir kompleksin proteininde

Mimari UC KOLDA DA AYNIDIR: girdi boyutu hep 367, parametre sayisi hep ayni.
Degisen tek sey AEV bloguna giren koordinatlardir. Bu bilerek boyledir;
mimariyi de degistirseydik olculen fark "geometrinin katkisi" degil
"geometri arti kapasite farki" olurdu.

Esli tohumlar (common random numbers)
-------------------------------------
Ayni tohumdaki iki kol ayni baslangic agirliklarini ve ayni yigin sirasini
gorur. Boylece kollar arasindaki fark, tohum gurultusunun buyuk bolumunden
arindirilmis olur; makalenin kullandigi protokolun aynisi.

UYARI: AEV-PLIG'in kendi `GraphDataset` sinifi `processed/<ad>.pt` dosyasini
varsa yeniden kullanir. Kollar ayni adi paylasirsa budanmis kol sessizce
budanmamis veriyle egitilir. Bu modul kendi veri kumesini bellekte kurar ve
o yolu hic kullanmaz.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

ARMS = ("full", "far", "mismatch")


def to_data_list(graphs, labels, ids):
    """Graf sozlugunu PyG Data listesine cevirir. Etiketler olceklenmemistir."""
    out = []
    for pid in ids:
        g = graphs.get(pid)
        if g is None:
            continue
        n, feats, edge_index, edge_attr = g
        out.append(Data(
            x=torch.tensor(np.array(feats), dtype=torch.float),
            edge_index=torch.tensor(np.array(edge_index), dtype=torch.long).transpose(1, 0),
            edge_attr=torch.tensor(np.array(edge_attr), dtype=torch.float),
            y=torch.tensor([float(labels[pid])], dtype=torch.float),
            pid=pid))
    return out


class Cfg:
    """training.py'nin bekledigi config nesnesinin en kucuk bicimi."""
    def __init__(self, hidden_dim=256, head=3, activation_function="leaky_relu"):
        self.hidden_dim = hidden_dim
        self.head = head
        self.activation_function = activation_function


def build_model(node_dim, edge_dim, cfg, device):
    from model_defs import GATv2Net
    return GATv2Net(node_dim, edge_dim, cfg).to(device)


def _seed_all(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, y_scaler):
    model.eval()
    pred, true, pids = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch).view(-1).cpu().numpy()
        pred.append(out)
        true.append(batch.y.view(-1).cpu().numpy())
        pids.extend(batch.pid)
    pred = np.concatenate(pred).reshape(-1, 1)
    true = np.concatenate(true).reshape(-1, 1)
    return (y_scaler.inverse_transform(pred).ravel(),
            y_scaler.inverse_transform(true).ravel(),
            pids)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def train_one(train_g, valid_g, test_g, labels, splits, seed, arm, out_dir,
              epochs=200, batch_size=128, lr=0.00012291937615434127,
              weight_decay=0.0, device=None, log_every=20):
    """Bir kolu bir tohumla egitir. En iyi dogrulama noktasini saklar."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{arm}_s{seed}"
    ckpt = os.path.join(out_dir, f"{tag}.pt")
    meta_path = os.path.join(out_dir, f"{tag}.json")
    if os.path.exists(meta_path):
        print(f"[{tag}] zaten var, atlaniyor")
        return json.load(open(meta_path))

    _seed_all(seed)   # ESLI TOHUM: baslangic agirliklari ve yigin sirasi

    tr = to_data_list(train_g, labels, splits["train"])
    va = to_data_list(valid_g, labels, splits["valid"])
    te = to_data_list(test_g, labels, splits["test"])
    if not tr or not va or not te:
        raise RuntimeError(f"[{tag}] bos bolme: tr={len(tr)} va={len(va)} te={len(te)}")

    # Etiket olcekleyici YALNIZCA egitim bolmesine uydurulur.
    y_scaler = StandardScaler().fit(
        np.array([float(labels[d.pid]) for d in tr]).reshape(-1, 1))

    def scale(dl):
        for d in dl:
            d.y = torch.tensor(
                y_scaler.transform([[float(labels[d.pid])]])[0], dtype=torch.float)
        return dl

    tr, va, te = scale(tr), scale(va), scale(te)

    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True, generator=gen)
    vl = DataLoader(va, batch_size=batch_size, shuffle=False)
    xl = DataLoader(te, batch_size=batch_size, shuffle=False)

    node_dim = tr[0].x.shape[1]
    edge_dim = tr[0].edge_attr.shape[1]
    model = build_model(node_dim, edge_dim, Cfg(), device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best, best_epoch, t0 = float("inf"), -1, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for batch in tl:
            batch = batch.to(device)
            opt.zero_grad()
            out = model(batch)
            loss = loss_fn(out, batch.y.view(-1, 1).to(device))
            loss.backward()
            opt.step()
            tot += loss.item() * len(batch.y)
        vp, vt, _ = predict(model, vl, device, y_scaler)
        v = rmse(vp, vt)
        if v < best:
            best, best_epoch = v, ep
            torch.save({"state_dict": model.state_dict(),
                        "node_dim": node_dim, "edge_dim": edge_dim,
                        "y_mean": float(y_scaler.mean_[0]),
                        "y_scale": float(y_scaler.scale_[0]),
                        "arm": arm, "seed": seed}, ckpt)
        if log_every and ep % log_every == 0:
            print(f"[{tag}] epoch {ep:3d}  egitim={tot / len(tr):.4f}  "
                  f"dogrulama RMSE={v:.4f}  (en iyi {best:.4f} @ {best_epoch})",
                  flush=True)

    sd = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(sd["state_dict"])
    tp, tt, tpid = predict(model, xl, device, y_scaler)
    meta = {"arm": arm, "seed": seed, "valid_rmse": best, "best_epoch": best_epoch,
            "test_rmse": rmse(tp, tt), "n_test": len(tp),
            "minutes": round((time.time() - t0) / 60, 1)}
    np.savez(os.path.join(out_dir, f"{tag}_test.npz"),
             pred=tp, true=tt, pid=np.array(tpid))
    json.dump(meta, open(meta_path, "w"), indent=1)
    print(f"[{tag}] BITTI  test RMSE={meta['test_rmse']:.4f}  "
          f"({meta['minutes']} dk)", flush=True)
    return meta
