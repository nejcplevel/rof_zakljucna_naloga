"""
Vprasanje 2: Kje je kapaciteta ceste?

Analiticno izpeljemo ravnovesni tok Phi_ravn(n) = (n/L)*V(n) in
poiscemo njegov maksimum (kapaciteto ceste). Rezultat numericno
preverimo z grobim iskanjem maksimuma po gosti mrezi vrednosti n.

Kapaciteta Phi_max je referencna vrednost za vsa naslednja vprasanja
(V3-V6): brez nje ne vemo, kateri Phi_0 sploh preizkusati.
"""

import numpy as np
import matplotlib.pyplot as plt


# ---------------------------------------------------------------
# KONFIGURACIJA - ista geometrija kot pri Vprasanju 1
# ---------------------------------------------------------------

L = 10.0          # km
V_MAX = 120.0     # km/h
N_MAX = 100.0     # vozil


def ravnovesna_hitrost(n, v_max, n_max):
    """Ravnovesna hitrost V(n) = v_max * (1 - n / n_max)."""
    return v_max * (1.0 - n / n_max)


def ravnovesni_tok(n, L, v_max, n_max):
    """Fundamentalni diagram: Phi_ravn(n) = (n/L) * V(n)."""
    return (n / L) * ravnovesna_hitrost(n, v_max, n_max)


def poisci_fiksne_tocke(phi_vhod, L, v_max, n_max):
    """Poisce n*, kjer velja Phi_ravn(n*) = phi_vhod.

    Enacba (n/L)*v_max*(1 - n/n_max) = phi_vhod je kvadratna v n:
        a*n^2 + b*n + c = 0
    z a = -v_max/(L*n_max), b = v_max/L, c = -phi_vhod.

    Parametri:
        phi_vhod : vhodni tok, za katerega iscemo ravnovesje [voz/h]
        L, v_max, n_max : parametri geometrije in V(n)

    Vrne:
        (n_stabilno, n_nestabilno) ali None, ce phi_vhod > Phi_max
        (nobenega ravnovesja ni, glej Vprasanje 2).
    """
    a = -v_max / (L * n_max)
    b = v_max / L
    c = -phi_vhod

    diskriminanta = b**2 - 4 * a * c
    if diskriminanta < 0.0:
        return None

    n1 = (-b - np.sqrt(diskriminanta)) / (2 * a)
    n2 = (-b + np.sqrt(diskriminanta)) / (2 * a)
    return (min(n1, n2), max(n1, n2))


# ---------------------------------------------------------------
# 1. ANALITICNA RESITEV
# ---------------------------------------------------------------

print("=" * 60)
print("1. ANALITICNA KAPACITETA")
print("=" * 60)

n_kap_analiticno = N_MAX / 2.0
V_kap_analiticno = ravnovesna_hitrost(n_kap_analiticno, V_MAX, N_MAX)
Phi_max_analiticno = N_MAX * V_MAX / (4.0 * L)

print(f"  n_kap  = n_max/2         = {n_kap_analiticno:.2f} vozil")
print(f"  V(n_kap)                 = {V_kap_analiticno:.2f} km/h")
print(f"  Phi_max = n_max*v_max/(4L) = {Phi_max_analiticno:.2f} voz/h")


# ---------------------------------------------------------------
# 2. NUMERICNO PREVERJANJE (grobo iskanje maksimuma)
# ---------------------------------------------------------------

print("\n" + "=" * 60)
print("2. NUMERICNO PREVERJANJE - iskanje maksimuma po mrezi")
print("=" * 60)

n_mreza = np.linspace(0.0, N_MAX, 100_001)
Phi_mreza = ravnovesni_tok(n_mreza, L, V_MAX, N_MAX)

i_max = np.argmax(Phi_mreza)
n_kap_numericno = n_mreza[i_max]
Phi_max_numericno = Phi_mreza[i_max]

print(f"  mreza ima {n_mreza.shape[0]} tock med 0 in {N_MAX:.0f}")
print(f"  najvecji Phi je pri n = {n_kap_numericno:.3f} vozil")
print(f"  ta Phi_max           = {Phi_max_numericno:.3f} voz/h")

napaka_n = abs(n_kap_numericno - n_kap_analiticno)
napaka_phi = abs(Phi_max_numericno - Phi_max_analiticno)
print(f"\n  razlika v n_kap:  {napaka_n:.4f} vozil "
      f"(locljivost mreze: {N_MAX/100_000:.4f})")
print(f"  razlika v Phi_max: {napaka_phi:.4f} voz/h")

assert napaka_n < N_MAX / 100_000, "NEUJEMANJE pri legi maksimuma!"
assert napaka_phi < 0.01, "NEUJEMANJE pri visini maksimuma!"
print("  -> analiticna in numericna kapaciteta se ujemata.")


# ---------------------------------------------------------------
# 3. GRAF FUNDAMENTALNEGA DIAGRAMA
# ---------------------------------------------------------------

fig, ax = plt.subplots(figsize=(7, 4.5))

ax.plot(n_mreza, Phi_mreza, color="#1F4E79", lw=2,
        label=r"$\Phi_{ravn}(n)=(n/L)V(n)$")
ax.plot(n_kap_analiticno, Phi_max_analiticno, "o", color="#D85A30",
        ms=9, zorder=5,
        label=f"kapaciteta: n={n_kap_analiticno:.0f}, "
              f"Φ_max={Phi_max_analiticno:.0f}")
ax.axvline(n_kap_analiticno, color="gray", ls=":", lw=1)
ax.axhline(Phi_max_analiticno, color="gray", ls=":", lw=1)

ax.set_xlabel("n [vozil]")
ax.set_ylabel(r"$\Phi_{ravn}$ [voz/h]")
ax.set_title("Fundamentalni diagram (L=10 km, v_max=120 km/h, "
              "n_max=100)")
ax.legend()
ax.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("fundamentalni_diagram.png", dpi=130)
print("\nGraf shranjen v fundamentalni_diagram.png")

print("\n" + "=" * 60)
print("4. PRIMER: FIKSNE TOCKE ZA Phi_vhod = 160 voz/h")
print("=" * 60)

phi_test = 160.0
fiksne_tocke = poisci_fiksne_tocke(phi_test, L, V_MAX, N_MAX)
n_stabilno, n_nestabilno = fiksne_tocke
print(f"  n* stabilno   = {n_stabilno:.2f} vozil "
      f"(Phi_ravn = {ravnovesni_tok(n_stabilno, L, V_MAX, N_MAX):.1f})")
print(f"  n* nestabilno = {n_nestabilno:.2f} vozil "
      f"(Phi_ravn = {ravnovesni_tok(n_nestabilno, L, V_MAX, N_MAX):.1f})")

# numericno preverjanje: poiscemo indekse, kjer mreza najblizje seka
# vodoravno crto pri phi_test, in primerjamo z analiticnima resitvama
i_levo = np.argmin(np.abs(Phi_mreza[n_mreza < N_MAX / 2] - phi_test))
i_desno = np.argmin(
    np.abs(Phi_mreza[n_mreza >= N_MAX / 2] - phi_test)) + \
    np.sum(n_mreza < N_MAX / 2)

print(f"\n  numericno (iz mreze): n_stabilno~{n_mreza[i_levo]:.2f}, "
      f"n_nestabilno~{n_mreza[i_desno]:.2f}")
assert abs(n_mreza[i_levo] - n_stabilno) < 0.01
assert abs(n_mreza[i_desno] - n_nestabilno) < 0.01
print("  -> analiticni in numericni n* se ujemata.")

print("\n" + "=" * 60)
print(f"ZAKLJUCEK: kapaciteta te ceste je Phi_max = "
      f"{Phi_max_analiticno:.0f} voz/h.")
print("Za naslednja vprasanja (V3-V6) ima smisel preizkusati Phi_0")
print("v razponu okrog te vrednosti, npr. 0.2, 0.4, 0.6, 0.8, 1.0 "
      "krat Phi_max.")
print("=" * 60)