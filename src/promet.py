"""
Vprasanje 1: Ali model pravilno racuna tokove in odvode?

To NI raziskovalna simulacija - je validacijski test. Za stiri odseke
iz zvezka rocno izracunamo prve tokove Phi_i in prvi Eulerjev korak,
nato preverimo, da koda (funkcije iz osnovnega modela) da enak rezultat.

Ce se rocni in kodni izracun ujemata, vemo, da je implementacija
kontinuitetne enacbe in relaksacije hitrosti pravilna, preden gremo
na katerokoli od naslednjih (bolj zanimivih) vprasanj.
"""

import numpy as np


# ---------------------------------------------------------------
# KONFIGURACIJA - vrednosti iz zvezka (za validacijo, ne raziskavo)
# ---------------------------------------------------------------

N = 4
L = 10.0          # km, dolzina enega odseka
V_MAX = 120.0     # km/h
N_MAX = 100.0     # vozil, kapaciteta enega odseka
TAU = 2.0 / 60    # h (2 minuti), en sam relaksacijski cas (brez beta)
PHI_0 = 100.0     # voz/h, vhodni tok pred odsekom 1

N0 = np.array([10.0, 15.0, 40.0, 50.0])
V0 = np.array([100.0, 90.0, 40.0, 20.0])

H = 1.0 / 60      # h (1 minuta), korak za rocno preverjen prvi korak


# ---------------------------------------------------------------
# FUNKCIJE MODELA (enake kot v model_osnovni.py)
# ---------------------------------------------------------------

def ravnovesna_hitrost(n, v_max, n_max):
    """Ravnovesna hitrost V(n) = v_max * (1 - n / n_max)."""
    return v_max * (1.0 - n / n_max)


def izracunaj_tokove(n, v, L):
    """Tok na izhodu vsakega odseka: Phi_i = (n_i / L) * v_i."""
    return (n / L) * v


def desna_stran(t, y, N, L, v_max, n_max, tau, phi_0):
    """Desna stran sistema ODE: y_dot = f(t, y). Glej model_osnovni.py."""
    n = y[:N]
    v = y[N:]

    Phi = izracunaj_tokove(n, v, L)
    Phi_vhod = np.concatenate(([phi_0], Phi[:-1]))

    n_dot = Phi_vhod - Phi
    v_dot = (ravnovesna_hitrost(n, v_max, n_max) - v) / tau

    return np.concatenate((n_dot, v_dot))


def euler_explicit_step(f, t, y, h, *arg):
    """En korak eksplicitne Eulerjeve metode: y_{k+1} = y_k + h*f(t,y_k)."""
    return y + h * f(t, y, *arg)


# ---------------------------------------------------------------
# 1. ROCNO PREVERJANJE PRVEGA TOKA
# ---------------------------------------------------------------

print("=" * 60)
print("1. ROCNO PREVERJANJE ZACETNIH TOKOV Phi_i = (n_i / L) * v_i")
print("=" * 60)

Phi_rocno = np.zeros(N)
for i in range(N):
    Phi_rocno[i] = (N0[i] / L) * V0[i]
    print(f"  odsek {i+1}: Phi_{i+1} = ({N0[i]:.0f}/{L:.0f}) * "
          f"{V0[i]:.0f} = {Phi_rocno[i]:.1f} voz/h")

Phi_koda = izracunaj_tokove(N0, V0, L)
print("\nPrimerjava z izracunaj_tokove():")
print("  rocno:", Phi_rocno)
print("  koda: ", Phi_koda)
assert np.allclose(Phi_rocno, Phi_koda), "NEUJEMANJE pri tokovih!"
print("  -> ujemata se.")


# ---------------------------------------------------------------
# 2. ROCNO PREVERJANJE ZACETNIH ODVODOV
# ---------------------------------------------------------------

print("\n" + "=" * 60)
print("2. ROCNO PREVERJANJE ODVODOV n_dot_i = Phi_(i-1) - Phi_i")
print("=" * 60)

Phi_vhod_rocno = np.concatenate(([PHI_0], Phi_rocno[:-1]))
n_dot_rocno = np.zeros(N)
for i in range(N):
    n_dot_rocno[i] = Phi_vhod_rocno[i] - Phi_rocno[i]
    print(f"  odsek {i+1}: n_dot_{i+1} = {Phi_vhod_rocno[i]:.1f} - "
          f"{Phi_rocno[i]:.1f} = {n_dot_rocno[i]:+.1f} voz/h")

print("\nRazlaga predznakov:")
print("  odsek 1: skoraj prazen, izteka vec kot priteka -> n pada")
print("  odsek 4: zelo gost in pocasen, priteka vec kot izteka "
      "-> n narasca (glej najino prejsnjo razpravo o odseku 4)")

V_zacetni = ravnovesna_hitrost(N0, V_MAX, N_MAX)
v_dot_rocno = (V_zacetni - V0) / TAU
print("\nOdvodi hitrosti v_dot_i = (V(n_i) - v_i) / tau:")
for i in range(N):
    print(f"  odsek {i+1}: V(n_{i+1})={V_zacetni[i]:.1f} km/h, "
          f"v_dot_{i+1} = ({V_zacetni[i]:.1f}-{V0[i]:.0f})/{TAU:.4f} "
          f"= {v_dot_rocno[i]:+.1f} km/h^2")

y0 = np.concatenate((N0, V0))
y_dot_koda = desna_stran(0.0, y0, N, L, V_MAX, N_MAX, TAU, PHI_0)

print("\nPrimerjava z desna_stran():")
print("  rocno n_dot:", n_dot_rocno)
print("  koda  n_dot:", y_dot_koda[:N])
print("  rocno v_dot:", v_dot_rocno)
print("  koda  v_dot:", y_dot_koda[N:])
assert np.allclose(n_dot_rocno, y_dot_koda[:N]), "NEUJEMANJE pri n_dot!"
assert np.allclose(v_dot_rocno, y_dot_koda[N:]), "NEUJEMANJE pri v_dot!"
print("  -> ujemata se.")


# ---------------------------------------------------------------
# 3. ROCNO PREVERJANJE PRVEGA EULERJEVEGA KORAKA
# ---------------------------------------------------------------

print("\n" + "=" * 60)
print(f"3. ROCNO PREVERJANJE PRVEGA EULERJEVEGA KORAKA (h={H*60:.0f} min)")
print("=" * 60)

y1_rocno = y0 + H * y_dot_koda
print("\ny_1 = y_0 + h * y_dot_0:")
for i in range(N):
    print(f"  n_{i+1}: {N0[i]:6.2f} + {H:.4f}*({n_dot_rocno[i]:+.1f}) "
          f"= {y1_rocno[i]:6.2f}")
for i in range(N):
    print(f"  v_{i+1}: {V0[i]:6.2f} + {H:.4f}*({v_dot_rocno[i]:+.1f}) "
          f"= {y1_rocno[N+i]:6.2f}")

y1_koda = euler_explicit_step(
    desna_stran, 0.0, y0, H, N, L, V_MAX, N_MAX, TAU, PHI_0)

print("\nPrimerjava z euler_explicit_step():")
print("  rocno:", np.round(y1_rocno, 3))
print("  koda: ", np.round(y1_koda, 3))
assert np.allclose(y1_rocno, y1_koda), "NEUJEMANJE pri Eulerjevem koraku!"
print("  -> ujemata se.")

print("\n" + "=" * 60)
print("VSI TRIJE TESTI USPESNI - model pravilno racuna tokove in "
      "odvode.")
print("=" * 60)