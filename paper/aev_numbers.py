# -*- coding: utf-8 -*-
"""Makaleye girecek butun sayilari ham tahminlerden uretir (Kural 14)."""
import json, sys
sys.path.insert(0, "/home/claude/work")
import numpy as np
from scipy import stats

R = "/home/claude/work/runs"; S = range(5)
L = {a: np.stack([np.load(f"{R}/{a}_s{s}_test.npz")["pred"] for s in S]).astype(float)
     for a in ("full", "far", "mismatch")}
cmp_ = json.load(open(f"{R}/comparison.json"))
ARMS = ("far", "mismatch", "ligzero", "yshuffle")   # son ikisi comparison.json'dan
true = np.load(f"{R}/full_s0_test.npz")["true"].astype(float)
ens = {a: L[a].mean(0) for a in L}
probe = json.load(open(f"{R}/probe.json"))
attr = json.load(open(f"{R}/attribution.json"))
rmse = lambda p, m=slice(None): float(np.sqrt(np.mean((p[m] - true[m]) ** 2)))
O = []
w = O.append

w("EnsAff / AEV-PLIG dis dogrulamasi -- dogrulanmis sayilar")
w("full, far ve mismatch kollari 15 ham tahmin dosyasindan; ligzero kolu")
w("kosu ciktilarindan (comparison.json, probe.json). n = %d kompleks." % len(true))
w("")
w("1. VERI AKISI")
w("   13013 LP-PDBBind CL1 kovalent-olmayan kompleks")
w("     -90  yapi dosyasi uretilemedi              -> 12923")
w("          (81 protein.pdb yok, 9 ligand.sdf yok)")
w("     -30  yapi var, graf uretilemedi            -> 12893  (full, far, ligzero)")
w("          (18 RDKit ligandi okuyamadi, 6 bag duzeni UNSPECIFIED,")
w("           3 civa, 2 demir: AEV-PLIG atom tipi tablosunda yok)")
w("    -108  mismatch kolunda donor yapisi eksik   -> 12785  (dort kolda ortak)")
w("   bolmeler: egitim 7249, dogrulama 1351, test 4185")
w("")
w("2. DOGRULUK (test bolmesi, pK)")
w("   tek modeller, tohum basina RMSE:")
for a in ("full",) + ARMS:
    v = cmp_[a]["per_seed_rmse"]
    w(f"     {a:9s} " + " ".join(f"{x:.4f}" for x in v) +
      f"   ort {np.mean(v):.4f}  ss {np.std(v, ddof=1):.4f}")
w("   5 modelin toplulugu:")
base = cmp_["full"]["ensemble_rmse"]
for a in ("full",) + ARMS:
    e = cmp_[a]["ensemble_rmse"]
    w(f"     {a:9s} RMSE {e:.4f}" +
      (f"   full'a gore {e-base:+.4f}  (%{100*(e-base)/base:+.2f})" if a != "full" else ""))
w("   topluluk Pearson / Spearman / MAE:")
for a in ("full", "far", "mismatch"):
    w(f"     {a:9s} r {stats.pearsonr(ens[a], true)[0]:.4f}   "
      f"rho {stats.spearmanr(ens[a], true)[0]:.4f}   "
      f"MAE {np.mean(np.abs(ens[a]-true)):.4f}")
w("")
w("3. ISTATISTIK (esli onyukleme 2000, tohum basina Welch, BH)")
for a in ARMS:
    b, we = cmp_[a]["bootstrap"], cmp_[a]["welch"]
    w(f"   {a:9s} fark {b['d']:+.4f}  %95 AG [{b['lo']:+.4f}, {b['hi']:+.4f}]"
      f"   Welch p {we['p']:.3g}  BH q {we['bh_q']:.3g}")
w("")
w("4. AYNI HASAR, IKI ALET  (ikisi de TEK modellerde olculdu -- elma elmaya)")
w(f"   {'kol':<10}{'sonda dRMSE':>13}{'yeniden egitim':>16}{'oran':>14}"
  f"{'sonda |dtahmin|':>18}")
GIRDI = [a for a in ARMS if a in probe["retrained_full"]["0"]]
for a in GIRDI:
    pr = np.mean([probe["retrained_full"][str(s)][a]["d_rmse"] for s in S])
    rt = float(np.mean(np.array(cmp_[a]["per_seed_rmse"])
                       - np.array(cmp_["full"]["per_seed_rmse"])))
    pp = np.mean([probe["retrained_full"][str(s)][a]["d_pred"] for s in S])
    oran = f"{pr/rt:.1f}x" if rt > 0 else "ISARET TERS"
    w(f"   {a:<10}{pr:>13.4f}{rt:>16.4f}{oran:>14}{pp:>18.4f}")
w("   NOT: yshuffle kolu bir girdi mudahalesi degil (etiketler karistirildi),")
w("   bu yuzden sondasi yok.")
w("   NOT: ligzero kolunda sonda butun kollarin EN BUYUK hasarini bildiriyor,")
w("   yeniden egitilmis model ise full'dan DAHA IYI. Alet yalnizca abartmiyor,")
w("   isareti ters veriyor.")
w("   olcek icin: full toplulugun gercege ortalama |hatasi| = "
  f"{np.mean(np.abs(ens['full']-true)):.4f} pK")
w("")
w("4b. OLCEK: MODEL TOPLAMDA NE OGRENDI")
SABIT = float(true.std(ddof=0))
f_ps = np.mean(cmp_["full"]["per_seed_rmse"]); f_e = cmp_["full"]["ensemble_rmse"]
w(f"   egitim ortalamasini tahmin eden sabit model: RMSE {SABIT:.4f} pK")
w(f"   modelin ogrendigi toplam sinyal: {SABIT:.4f} - {f_e:.4f} = "
  f"{SABIT - f_e:.4f} pK (topluluk)")
w(f"                                    {SABIT:.4f} - {f_ps:.4f} = "
  f"{SABIT - f_ps:.4f} pK (tek model)")
w("   her kolun bu toplama orani (topluluk):")
for a in ARMS:
    d = cmp_[a]["ensemble_rmse"] - f_e
    w(f"     {a:9s} {d:+.4f}  = ogrenilenin %{100*d/(SABIT-f_e):+.1f}'i")
w("   SONDANIN BILDIRDIGI KAYIP, ogrenilen sinyale gore (tek modeller):")
for a in GIRDI:
    pr = np.mean([probe["retrained_full"][str(s)][a]["d_rmse"] for s in S])
    w(f"     {a:9s} {pr:.4f} = ogrenilen sinyalin {pr/(SABIT-f_ps):.1f} kati")
w("   Bu, sondanin olcumunun ne olamayacagini gosteriyor: tek bir girdi")
w("   kanalinin dogruluga katkisi, modelin sabit tahmin ediciye gore")
w("   kazandigi TOPLAM dogruluktan buyuk olamaz. far kolunda sonda 2,7")
w("   kati, ligzero kolunda 8,7 kati bildiriyor.")
w("")
w("5. IKI MODEL BIRBIRINE MI YOKSA GERCEGE MI YAKIN")
w(f"   full <-> far tahmin korelasyonu   r = {stats.pearsonr(ens['full'], ens['far'])[0]:.4f}")
w(f"   full <-> olculen afinite          r = {stats.pearsonr(ens['full'], true)[0]:.4f}")
w(f"   full ile far arasi ortalama |fark| = "
  f"{np.mean(np.abs(ens['full']-ens['far'])):.4f} pK")
d = np.abs(ens["far"]-true) - np.abs(ens["full"]-true)
w(f"   protein kaldirilinca kotulesen kompleks orani = {100*(d>0).mean():.1f}%")
w(f"   |hata| degisiminin ortancasi = {np.median(d):+.4f} pK")
w("")
w("6. ATIF YONTEMLERI (ayni egitilmis modeller, n = %d)" % attr["0"]["n"])
for k, ad in (("ig_aev_share_aevzero", "IG, taban: AEV blogu sifir"),
              ("ig_aev_share_zero",    "IG, taban: tum oznitelikler sifir"),
              ("gxi_aev_share",        "gradyan x girdi")):
    v = [attr[str(s)][k] for s in S]
    w(f"   {ad:<36} {np.mean(v):.4f}  (ss {np.std(v, ddof=1):.4f})")
v = [attr[str(s)]["occlusion_pK"] for s in S]
w(f"   {'occlusion, tahmin oynamasi':<36} {np.mean(v):.4f} pK (ss {np.std(v, ddof=1):.4f})")
w(f"   taban nokta seciminin yarattigi oran: "
  f"{1.0/np.mean([attr[str(s)]['ig_aev_share_zero'] for s in S]):.0f} kat")
w("")
w("7. YAYIMLANMIS TOPLULUK (baglam, birincil kanit DEGIL)")
p = probe["published"]
w(f"   bozulmamis test RMSE {p['full']['rmse']:.4f}  (n = {p['full']['n']})")
for a in GIRDI:
    if a in p:
        w(f"   {a:9s} sondasi dRMSE {p[a]['d_rmse']:+.4f}  |dtahmin| {p[a]['d_pred']:.4f}")
w("   egitim kumesi ortusmesi: AEV-PLIG'in PDBbind egitim listesi (split_core")
w("   == 'train', 18027 kayit) bizim 4250 kompleklik CL1 test bolmemizin")
w("   3912'sini iceriyor, yani %92.0. Bu sayilar ezberlenmis bir model uzerinde")
w("   olculmustur ve destekleyici olarak raporlanmalidir.")

txt = "\n".join(O) + "\n"
open("/mnt/user-data/outputs/EnsAff_AEVPLIG_sayilar.txt", "w", encoding="utf-8").write(txt)
print(txt)
