# -*- coding: utf-8 -*-
r"""Iki olcum aleti: cikarim aninda sonda ve yeniden egitilmis kol.

Makalenin merkez iddiasi sudur: egitilmis bir modelin girdisini bozup
ciktinin ne kadar oynadigina bakmak, modelin o kanali KULLANDIGINI
gostermez. Bu modul ayni hasari iki bicimde uygular:

    sonda (probe)     model degistirilmemis veriyle egitilir, hasar yalnizca
                      degerlendirmede verilir
    yeniden egitim    hasar egitimde de vardir; model bastan ogrenir

Ikisi ayni yone isaret ederse kanal gercekten kullanilmaktadir. Sonda buyuk
bir duyarlilik bildirip yeniden egitim hicbir sey kaybetmiyorsa, sondanin
olctugu sey kullanim degil dagilim disiligidir.

Ayrica yayimlanmis 10 modelli toplulugu da ayni sondadan gecirir; boylece
sonucun bu calismanin kendi egitimine ozgu olmadigi gorulur.
"""
from __future__ import annotations

import glob
import json
import os
import pickle

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from arms import Cfg, build_model, rmse, to_data_list


def load_checkpoint(path, device):
    sd = torch.load(path, map_location=device, weights_only=True)
    model = build_model(sd["node_dim"], sd["edge_dim"], Cfg(), device)
    model.load_state_dict(sd["state_dict"])
    model.eval()
    return model, sd["y_mean"], sd["y_scale"]


def load_published(repo_root, device, n_max=10):
    """Yayimlanmis AEV-PLIG toplulugunu ve kendi olcekleyicisini yukler.

    Olcekleyici MUTLAKA yayimlanmis olandir: yeni uydurulmus bir olcekleyici
    yayimlanmis agirliklarla tutarsiz olur ve karsilastirmayi bozar.
    """
    d = os.path.join(repo_root, "output", "trained_models")
    files = sorted(glob.glob(os.path.join(d, "model_GATv2Net_*_[0-9].model")))[:n_max]
    if not files:
        raise FileNotFoundError(f"yayimlanmis agirlik bulunamadi: {d}")
    scaler_path = [p for p in glob.glob(os.path.join(d, "*.pickle"))]
    if not scaler_path:
        raise FileNotFoundError("yayimlanmis y olcekleyicisi bulunamadi")
    with open(scaler_path[0], "rb") as fh:
        y_scaler = pickle.load(fh)

    models = []
    for f in files:
        sd = torch.load(f, map_location=device, weights_only=True)
        sd = sd.get("state_dict", sd)
        node_dim = sd["GNN_layers.0.lin_l.weight"].shape[1]
        edge_dim = sd["GNN_layers.0.lin_edge.weight"].shape[1]
        m = build_model(node_dim, edge_dim, Cfg(), device)
        m.load_state_dict(sd)
        m.eval()
        models.append(m)
    print(f"[yayimlanmis] {len(models)} model yuklendi, dugum boyutu {node_dim}")
    return models, y_scaler


@torch.no_grad()
def _raw(model, loader, device):
    out, pids = [], []
    for b in loader:
        b = b.to(device)
        out.append(model(b).view(-1).cpu().numpy())
        pids.extend(b.pid)
    return np.concatenate(out), pids


def evaluate(models, y_mean, y_scale, graphs, labels, ids, device, batch_size=128):
    """Bir model ya da model listesi icin tahmin ve RMSE dondurur."""
    data = to_data_list(graphs, labels, ids)
    if not data:
        return None
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    if not isinstance(models, (list, tuple)):
        models = [models]
    preds, pids = [], None
    for m in models:
        p, pids = _raw(m, loader, device)
        preds.append(p)
    pred = np.mean(preds, axis=0) * y_scale + y_mean
    true = np.array([float(labels[p]) for p in pids])
    return {"pid": np.array(pids), "pred": pred, "true": true,
            "rmse": rmse(pred, true), "n": len(pred)}


def probe_battery(models, y_mean, y_scale, graph_sets, labels, ids, device,
                  reference="full"):
    """Ayni modeli farkli mudahalelerle uretilmis graflarda degerlendirir.

    graph_sets: {"full": {...}, "far": {...}, "mismatch": {...}}
    Donen degerler referans kola gore DEGISIMdir; ortak kimlikler uzerinden
    eslestirilir, boylece bir mudahalede dusen kompleksler farki sismez.
    """
    base = evaluate(models, y_mean, y_scale, graph_sets[reference], labels, ids, device)
    if base is None:
        return {}
    out = {reference: {"rmse": base["rmse"], "n": base["n"],
                       "d_rmse": 0.0, "d_pred": 0.0}}
    base_map = dict(zip(base["pid"], base["pred"]))
    for name, gs in graph_sets.items():
        if name == reference:
            continue
        res = evaluate(models, y_mean, y_scale, gs, labels, ids, device)
        if res is None:
            continue
        pos = {p: i for i, p in enumerate(res["pid"])}
        common = [p for p in res["pid"] if p in base_map]
        sel = np.array([pos[p] for p in common], dtype=int)
        pr = res["pred"][sel]
        tr = res["true"][sel]
        br = np.array([base_map[p] for p in common])
        bt = np.array([float(labels[p]) for p in common])
        out[name] = {"rmse": rmse(pr, tr), "n": len(common),
                     "d_rmse": rmse(pr, tr) - rmse(br, bt),
                     "d_pred": float(np.mean(np.abs(pr - br)))}
    return out


def run(out_dir, graph_sets, labels, test_ids, device, repo_root=None,
        arms=("full",), seeds=(0, 1, 2, 3, 4)):
    """Her egitilmis full kol icin sonda bataryasi; istege bagli yayimlanmis topluluk."""
    report = {"retrained_full": {}, "published": None}
    for s in seeds:
        ck = os.path.join(out_dir, f"full_s{s}.pt")
        if not os.path.exists(ck):
            continue
        m, ym, ys = load_checkpoint(ck, device)
        report["retrained_full"][s] = probe_battery(
            m, ym, ys, graph_sets, labels, test_ids, device)
        print(f"[sonda] full_s{s}: " + json.dumps(report["retrained_full"][s]))
    if repo_root:
        try:
            models, sc = load_published(repo_root, device)
            ym = float(np.ravel(sc.mean_)[0])
            ys = float(np.ravel(sc.scale_)[0])
            report["published"] = probe_battery(
                models, ym, ys, graph_sets, labels, test_ids, device)
            print("[sonda] yayimlanmis topluluk: " + json.dumps(report["published"]))
        except Exception as e:
            print("[sonda] yayimlanmis topluluk atlandi:", e)
    json.dump(report, open(os.path.join(out_dir, "probe.json"), "w"), indent=1)
    return report
