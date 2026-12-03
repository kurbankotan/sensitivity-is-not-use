# -*- coding: utf-8 -*-
r"""AEV-PLIG graflarini kullanicinin kendi yapi onbelleginden uretir.

Neden bu dosya var
------------------
AEV-PLIG'in kendi `generate_pdbbind_graphs.py` dosyasi PDBbind kayit
gerektiren bir dizin duzenini ve .mol2 ligandlari varsayiyor. Bu projenin
yapi onbellegi ise RCSB'den kuruldu ve su duzende:

    <STRUCT>/<id>/protein.pdb
    <STRUCT>/<id>/ligand.sdf

Burada yapilan tek degisiklik okuma yolu ve ligand bicimidir. Ozellik
tanimi, radyal katsayilar ve dugum/kenar yapisi AEV-PLIG ile birebir
aynidir; boylece yayimlanmis agirliklar ayni girdiyi gorur.

Mudahaleler
-----------
Mudahaleler OZELLIK uzayinda degil KOORDINAT uzayinda tanimlanir. Sebebi
sudur: AEV'de ligand atomlari atom numarasi 6 ile kodlaniyor ve bu, protein
atom tipi tablosunun 6. kanali ("C;4;2;2;0;0", yani CH2) ile ayni kanala
dusuyor. Oyleyse "protein kanallarini sifirla" demek temiz bir mudahale
degildir. Koordinat uzerinden calisinca bu cakisma hic dogmaz.

    none      degistirilmemis kompleks
    far       protein atomlari radyal kesmenin otesine tasinir. Proteinin
              AEV'ye katkisi tam olarak sifir olur, ligandin kendi ic
              geometrisi korunur. Makaledeki "butun mesafeleri 8 A yap"
              kolunun birebir karsiligi (AEV kesmesi 5.1 A).
    mismatch  ligand BASKA bir kompleksin proteinine yerlestirilir; donor
              protein, kendi cebinin agirlik merkezi alici ligandin agirlik
              merkeziyle cakisacak bicimde oteleniyor. Ozellik dagilimi
              alan ici kalir, yalnizca ligand-protein eslesmesi yanlistir.

`mismatch` onemlidir: cikarim aninda hasar vermenin en bilinen itirazi,
girdinin dagilim disina dusmesidir. Bu kol o itirazi kapatir.
"""
from __future__ import annotations

import os
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

# AEV-PLIG deposundan (BSD 3-Clause, Valsson ve ark., OPIG) alinan islevler.
#
# DIKKAT: generate_pdbbind_graphs.py MODUL DUZEYINDE kod icerir; dosyanin
# sonunda butun PDBbind'i isleyen bir dongu vardir. Dosyayi duz ice aktarmak
# o donguyu calistirir. Bu yuzden kaynak ayristirilir ve YALNIZCA ice
# aktarmalar ile islev tanimlari calistirilir. Islevler boylece pinlenmis
# commit ile bayt bayt ayni kalir; elle kopyalamanin yazim hatasi riski yok.
def _load_upstream(repo_root):
    import ast
    import types
    src = open(os.path.join(repo_root, "generate_pdbbind_graphs.py"),
               encoding="utf-8").read()
    tree = ast.parse(src)
    tree.body = [n for n in tree.body
                 if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    mod = types.ModuleType("aevplig_upstream")
    mod.__dict__["__file__"] = os.path.join(repo_root, "generate_pdbbind_graphs.py")
    exec(compile(tree, mod.__dict__["__file__"], "exec"), mod.__dict__)
    return mod


_UP = None


def upstream(repo_root=None):
    """Ust akis islevleri bir kez yukler ve onbellege alir."""
    global _UP
    if _UP is None:
        if repo_root is None:
            raise RuntimeError("ilk cagride repo_root verilmeli")
        _UP = _load_upstream(repo_root)
    return _UP

# ANI-2x radyal katsayilari: AEV-PLIG'in yayimlanmis degerleri.
RCR = 5.1
ETAR = torch.tensor([19.7])
RSR = torch.tensor([0.80, 1.07, 1.34, 1.61, 1.88, 2.14, 2.41, 2.68,
                    2.95, 3.22, 3.49, 3.76, 4.03, 4.29, 4.56, 4.83])
RADIAL_COEFS = [RCR, ETAR, RSR]

# Dugum oznitelik vektorunun bolunmesi. Yayimlanmis agirligin ilk katmani
# (768, 367) oldugu icin bu sayilar dogrulanmistir, varsayim degildir.
N_LIGAND_FEATS = 15          # element one-hot(10) + komsu(2) + valans + aromatik + halka
N_AEV = 352                  # 22 atom tipi kanali x 16 radyal kabuk
N_NODE_FEATS = N_LIGAND_FEATS + N_AEV   # 367
AEV_SLICE = slice(N_LIGAND_FEATS, N_NODE_FEATS)

FAR_OFFSET = 500.0           # A; kesmenin (5.1 A) cok otesi


# --- tur indisleri: torchani surumunden bagimsiz --------------------------
# torchani 2.2.4'te (AEV-PLIG'in kendi ortam dosyasinin pinledigi surum)
# SpeciesConverter((nums, coords)) bir NamedTuple donduruyordu ve ust akis
# kodu bunu sc.species diye okuyordu. torchani 2.15'te ayni cagri duz bir
# demet donduruyor; sc.species AttributeError veriyor. Colab bugun 2.15
# kuruyor, bu yuzden butun kompleksler sessizce basarisiz oluyordu.
#
# Burada surum pinlemiyoruz. Sebebi sudur: sayisal AEV hesabinin tamami
# depoda gomulu olan torchani_mod icinde ve o surumle birlikte degismiyor.
# Gercek torchani'den alinan tek sey atom numarasi -> tur indisi tablosudur.
# Dolayisiyla cikti surume guvenerek degil DOGRUDAN SINANARAK dogrulanir:
# symbols listesi 1..22 elementleridir, oyleyse Z atom numarasinin indisi
# her zaman Z-1 olmalidir. Ilk cagride bu esitlik denetlenir; tutmazsa
# calistirma durur.
_SC = None
_SC_CHECKED = False
_AEVC = None
_SYMBOLS = None


def _symbols():
    global _SYMBOLS
    if _SYMBOLS is None:
        import qcelemental as qcel
        _SYMBOLS = [qcel.periodictable.to_symbol(i) for i in range(1, 23)]
    return _SYMBOLS


def _species_idx(atomicnums, coordinates):
    """Atom numarasi tensorunu tur indisi tensorune cevirir."""
    global _SC, _SC_CHECKED
    import torchani
    syms = _symbols()
    if _SC is None:
        _SC = torchani.SpeciesConverter(syms)

    species = None
    try:                                   # yeni imza: converter(atomic_nums)
        out = _SC(atomicnums)
        if torch.is_tensor(out) and tuple(out.shape) == tuple(atomicnums.shape):
            species = out
    except Exception:
        species = None
    if species is None:                    # eski imza: converter((nums, coords))
        out = _SC((atomicnums, coordinates))
        species = getattr(out, "species", None)
        if species is None:
            species = out[0]

    if not _SC_CHECKED:
        beklenen = atomicnums.to(torch.int64) - 1
        if not torch.equal(species.to(torch.int64), beklenen):
            raise RuntimeError(
                "torchani tur indisleri beklenenden farkli. symbols listesi "
                "1..22 elementleri oldugu icin indis Z-1 olmaliydi. Ornek: "
                f"atom numaralari {atomicnums.flatten()[:8].tolist()} -> "
                f"indis {species.flatten()[:8].tolist()}. Mudahale etmeden "
                "once bunun sebebini anlamak gerekir.")
        _SC_CHECKED = True
    return species


def _aev_computer():
    """AEVComputer'i bir kez kurar. Ust akistaki katsayilarla birebir ayni."""
    global _AEVC
    if _AEVC is None:
        import torchani_mod
        one = torch.tensor([1.0])
        _AEVC = torchani_mod.AEVComputer(RCR, 2.0, ETAR, RSR,
                                         one, one, one, one, len(_symbols()))
    return _AEVC


def read_ligand(path: str):
    """SDF ligandini 3B koordinatlariyla okur, hidrojenleri koordinatli ekler."""
    mol = None
    if path.endswith(".sdf"):
        sup = Chem.SDMolSupplier(path, sanitize=True, removeHs=False)
        for m in sup:
            if m is not None:
                mol = m
                break
    elif path.endswith(".mol2"):
        mol = Chem.MolFromMol2File(path, sanitize=True, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    return Chem.AddHs(mol, addCoords=True)


def _centroid(df: pd.DataFrame) -> np.ndarray:
    return df[["X", "Y", "Z"]].to_numpy(dtype=float).mean(axis=0)


def _pocket(target: pd.DataFrame, centre: np.ndarray, radius: float = 12.0) -> pd.DataFrame:
    """Verilen merkezin cevresindeki protein atomlari (donor cebi secimi icin)."""
    xyz = target[["X", "Y", "Z"]].to_numpy(dtype=float)
    keep = np.linalg.norm(xyz - centre, axis=1) <= radius
    return target[keep]


def build_target(intervention, prot_path, lig_df, atom_keys,
                 donor_prot_path=None, donor_lig_path=None):
    """Mudahaleye gore AEV'de kullanilacak protein atom tablosunu dondurur.

    `far` durumunda bos bir tablo doner: protein atomu yoksa proteinin
    radyal AEV'ye katkisi tanimi geregi sifirdir, bu da butun protein-ligand
    mesafelerini kesmenin otesine itmekle ayni seydir.
    """
    up = upstream()
    if intervention == "far":
        # Protein dosyasini ayristirmaya gerek yok. Bos tablo, butun protein
        # atomlarini kesmenin otesine itmekle ayni seydir ve 13013 gereksiz
        # PDB ayristirmasini ortadan kaldirir.
        return pd.DataFrame(columns=["ATOM_INDEX", "ATOM_TYPE", "X", "Y", "Z"])

    if intervention == "mismatch":
        if donor_prot_path is None or donor_lig_path is None:
            raise ValueError("mismatch kolu donor protein ve donor ligand ister")
        donor = up.LoadPDBasDF(donor_prot_path, atom_keys)
        donor_lig = read_ligand(donor_lig_path)
        if donor_lig is None:
            return None
        donor_lig_df = up.LoadMolasDF(donor_lig)
        # Donor cebini, alici ligandin agirlik merkezine otele.
        shift = _centroid(lig_df) - _centroid(donor_lig_df)
        donor = donor.copy()
        donor[["X", "Y", "Z"]] = donor[["X", "Y", "Z"]].to_numpy(dtype=float) + shift
        return donor

    return up.LoadPDBasDF(prot_path, atom_keys)


def graph_for(pdb_id, struct_root, atom_keys, atom_map, intervention="none",
              donor_id=None):
    """Tek bir kompleksin grafini uretir.

    (graf, None) ya da (None, sebep) dondurur. Sebebi dondurmek onemli:
    onceki surum butun hatalari yutuyordu ve 13013 kompleksin hepsi
    basarisiz oldugunda ekranda tek bir sebep gorunmuyordu.
    """
    prot = os.path.join(struct_root, pdb_id, "protein.pdb")
    lig = os.path.join(struct_root, pdb_id, "ligand.sdf")
    if not os.path.exists(prot):
        return None, "protein.pdb yok"
    if not os.path.exists(lig):
        return None, "ligand.sdf yok"
    mol = read_ligand(lig)
    if mol is None:
        return None, "ligand okunamadi (RDKit)"

    try:
        lig_df = upstream().LoadMolasDF(mol)
    except Exception as e:
        return None, f"ligand tablosu: {type(e).__name__}: {e}"
    if len(lig_df) == 0:
        return None, "ligandda agir atom yok"

    donor_prot = donor_lig = None
    if intervention == "mismatch":
        if donor_id is None:
            return None, "donor atanmadi"
        donor_prot = os.path.join(struct_root, donor_id, "protein.pdb")
        donor_lig = os.path.join(struct_root, donor_id, "ligand.sdf")
        if not (os.path.exists(donor_prot) and os.path.exists(donor_lig)):
            return None, "donor yapisi diskte yok"

    try:
        target = build_target(intervention, prot, lig_df, atom_keys,
                              donor_prot, donor_lig)
    except Exception as e:
        return None, f"protein tablosu: {type(e).__name__}: {e}"
    if target is None:
        return None, "donor ligandi okunamadi"
    if intervention != "far" and len(target) == 0:
        return None, "proteinde kullanilabilir ATOM kaydi yok"

    try:
        mol_df, aevs = _aevs(target, mol, lig_df, atom_map)
    except Exception as e:
        return None, f"AEV: {type(e).__name__}: {e}"
    try:
        graph = upstream().mol_to_graph(mol, mol_df, aevs)
    except Exception as e:
        return None, f"graf: {type(e).__name__}: {e}"
    if graph is None or graph[0] == 0:
        return None, "graf bos"

    # mol_to_graph features'i numpy dizisi degil LISTE dondurur; dogrudan
    # .shape okumak AttributeError verirdi.
    feats = np.asarray(graph[1], dtype=float)
    if feats.ndim != 2 or feats.shape[1] != N_NODE_FEATS:
        return None, f"dugum boyutu {feats.shape}, beklenen (*, {N_NODE_FEATS})"
    return graph, None


def _aevs(target, mol, lig_df, atom_map):
    """GetMolAEVs_extended'in protein tablosu disaridan verilen bicimi.

    Ust akis islev protein dosyasini kendi okuyor; mudahale edebilmek icin
    ayni hesabi onceden hazirlanmis bir tablo uzerinde tekrarliyoruz. Sayisal
    tanim degismiyor: ayni kesme, ayni kabuklar, ayni tur sayisi.
    """
    cutoff = RCR + 0.1
    tgt = target
    if len(tgt):
        for ax in ("X", "Y", "Z"):
            tgt = tgt[tgt[ax] < float(lig_df[ax].max()) + cutoff]
            tgt = tgt[tgt[ax] > float(lig_df[ax].min()) - cutoff]
        tgt = tgt.merge(atom_map, on="ATOM_TYPE", how="left")
        tgt = tgt.dropna(subset=["ATOM_NR"])

    mol_len = torch.tensor(len(lig_df))
    nums = np.ones(int(mol_len)) * 6
    if len(tgt):
        nums = np.append(nums, tgt["ATOM_NR"].to_numpy())
    atomicnums = torch.tensor(nums, dtype=torch.int64).unsqueeze(0)

    coords = lig_df[["X", "Y", "Z"]]
    if len(tgt):
        coords = pd.concat([coords, tgt[["X", "Y", "Z"]]])
    coordinates = torch.tensor(coords.to_numpy(dtype=float)).unsqueeze(0)

    species = _species_idx(atomicnums, coordinates)
    aev = _aev_computer().forward((species, coordinates), mol_len)
    keep = list(np.arange(len(_symbols()) * len(ETAR) * len(RSR)))
    return lig_df, aev.aevs.squeeze(0)[:int(mol_len), keep]


def donor_map(ids, seed=0):
    """Her kimlige, kendisi olmayan sabit bir donor atar (devrik eslesme)."""
    ids = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    # sabit noktalari kaydir, hicbir kompleks kendi proteinini almasin
    for i in range(len(perm)):
        if perm[i] == i:
            j = (i + 1) % len(perm)
            perm[i], perm[j] = perm[j], perm[i]
    return {ids[i]: ids[perm[i]] for i in range(len(ids))}


def build(ids, struct_root, repo_root, intervention="none", seed=0, out=None,
          log_every=500, fail_fast=50):
    """Bir kimlik listesi icin graf sozlugu uretir ve istege bagli olarak yazar."""
    upstream(repo_root)          # ust akis islevlerini bir kez yukle
    atom_keys = pd.read_csv(os.path.join(repo_root, "data/PDB_Atom_Keys.csv"), sep=",")
    atom_map = pd.DataFrame(pd.unique(atom_keys["ATOM_TYPE"]))
    atom_map[1] = list(np.arange(len(atom_map)) + 1)
    atom_map = atom_map.rename(columns={0: "ATOM_TYPE", 1: "ATOM_NR"})

    donors = donor_map(ids, seed) if intervention == "mismatch" else {}
    graphs, failed = {}, []
    reasons, first_seen = Counter(), {}
    for k, pid in enumerate(ids):
        g, why = graph_for(pid, struct_root, atom_keys, atom_map, intervention,
                           donors.get(pid))
        if g is None:
            failed.append(pid)
            reasons[why] += 1
            if why not in first_seen:
                first_seen[why] = pid
                # Ilk ornegi HEMEN yazdir: bir saat bekleyip sonunda sifir
                # graf gormek yerine ilk saniyelerde ne oldugu gorulsun.
                if len(first_seen) <= 4:
                    print(f"  [{intervention}] ilk hata ({pid}): {why}", flush=True)
        else:
            graphs[pid] = g
        if fail_fast and (k + 1) == fail_fast and not graphs:
            ust = reasons.most_common(1)[0]
            raise RuntimeError(
                f"[{intervention}] ilk {fail_fast} kompleksin hepsi basarisiz "
                f"oldu, calistirmayi burada durdurdum. En sik sebep "
                f"({ust[1]}/{fail_fast}): {ust[0]}")
        if log_every and (k + 1) % log_every == 0:
            print(f"  [{intervention}] {k + 1}/{len(ids)}  basarisiz={len(failed)}",
                  flush=True)
    print(f"[{intervention}] graf={len(graphs)} basarisiz={len(failed)}")
    for why, n in reasons.most_common(6):
        print(f"    {n:6d}  {why}   (ornek: {first_seen[why]})")
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as fh:
            pickle.dump({"graphs": graphs, "failed": failed,
                         "intervention": intervention, "seed": seed}, fh)
    return graphs, failed
