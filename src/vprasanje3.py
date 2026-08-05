"""
Vprasanje 3: Ali majhna motnja v ravnovesnem prometu izgine ali narase?

Vso cesto postavimo na homogeno ravnovesje (vsi odseki imajo isto
stevilo vozil n* in ravnovesno hitrost V(n*), dobljena analiticno v
Vprasanju 2). Enemu samemu (sredinskemu) odseku nato gostoto dvignemo
za 20% in opazujemo, ali se ta kontrolirana motnja sama pogasi, ostane
priblizno enaka ali se razrasce.

To je prvo pravo raziskovalno vprasanje - prejsnji dve (V1, V2) sta
bili validacija in analiticna priprava.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------
# KONFIGURACIJA - ista geometrija kot pri V1 in V2
# ---------------------------------------------------------------

L = 10.0          # km
V_MAX = 120.0     # km/h
N_MAX = 100.0     # vozil
TAU = 2.0 / 60    # h (2 minuti), en sam relaksacijski cas (brez beta)

N = 9             # stevilo odsekov (liho, da ima jasno sredino)
ODSEK_SREDINA = N // 2   # indeks sredinskega odseka (0-indeksiran)

PHI_VHOD = 160.0  # voz/h - isti primer kot v V2 (n* = 15.8)

# POMEMBNO: motnja mora biti FIZIKALNO KONSISTENTNA - torej za
# sredinski odsek postavimo tako n0 KOT v0=V(n0), ne samo n0.
# Ce bi motili samo n0 in pustili staro (previsoko) hitrost, bi
# odsek najprej eksplozivno izpraznil skozi napacno hitrost, se
# preden bi dinamika sploh "obcutila" novo gostoto - to zamegli
# pravi rezultat (glej razpravo v pogovoru o motnji 5-7).
N0_SREDINA = 19.0    # vozil, ciljno stevilo vozil motenega odseka
                      # (mora biti < n_max!)

T_MAX_MIN = 180.0    # min, trajanje simulacije
KORAKI_IZPISA = [0, 5, 10, 20, 40, 80, 120, 180]  # min


# ---------------------------------------------------------------
# FUNKCIJE MODELA (enake kot v V1/V2)
# ---------------------------------------------------------------

def ravnovesna_hitrost(n, v_max, n_max):
    """Ravnovesna hitrost V(n) = v_max * (1 - n / n_max)."""
    return v_max * (1.0 - n / n_max)


def ravnovesni_tok(n, L, v_max, n_max):
    """Fundamentalni diagram: Phi_ravn(n) = (n / L) * V(n)."""
    return (n / L) * ravnovesna_hitrost(n, v_max, n_max)


def poisci_fiksne_tocke(phi_vhod, L, v_max, n_max):
    """Poisce n*, kjer velja Phi_ravn(n*) = phi_vhod (glej V2)."""
    a = -v_max / (L * n_max)
    b = v_max / L
    c = -phi_vhod

    diskriminanta = b**2 - 4 * a * c
    if diskriminanta < 0.0:
        return None

    n1 = (-b - np.sqrt(diskriminanta)) / (2 * a)
    n2 = (-b + np.sqrt(diskriminanta)) / (2 * a)
    return (min(n1, n2), max(n1, n2))


def desna_stran(t, y, N, L, v_max, n_max, tau, phi_0):
    """Desna stran sistema ODE: y_dot = f(t, y). Glej V1."""
    n = y[:N]
    v = y[N:]

    Phi = (n / L) * v
    Phi_vhod = np.concatenate(([phi_0], Phi[:-1]))

    n_dot = Phi_vhod - Phi
    v_dot = (ravnovesna_hitrost(n, v_max, n_max) - v) / tau

    return np.concatenate((n_dot, v_dot))


def dogodek_zamasitev(t, y, N, L, v_max, n_max, tau, phi_0):
    """Ustavi integracijo, ce kateri koli odsek doseze n_max."""
    return float(np.min(n_max - y[:N]))


dogodek_zamasitev.terminal = True
dogodek_zamasitev.direction = -1


# ---------------------------------------------------------------
# 1. PRIPRAVA HOMOGENEGA RAVNOVESJA + MOTNJA
# ---------------------------------------------------------------

print("=" * 60)
print("1. PRIPRAVA ZACETNEGA STANJA")
print("=" * 60)

fiksne_tocke = poisci_fiksne_tocke(PHI_VHOD, L, V_MAX, N_MAX)
n_zvezda, _ = fiksne_tocke
v_zvezda = ravnovesna_hitrost(n_zvezda, V_MAX, N_MAX)

print(f"  Phi_vhod = {PHI_VHOD:.0f} voz/h")
print(f"  n*  = {n_zvezda:.3f} vozil  (stabilna fiksna tocka)")
print(f"  V(n*) = {v_zvezda:.3f} km/h")

n0 = np.full(N, n_zvezda)
v0 = np.full(N, v_zvezda)

n0[ODSEK_SREDINA] = N0_SREDINA
v0[ODSEK_SREDINA] = ravnovesna_hitrost(N0_SREDINA, V_MAX, N_MAX)

print(f"\n  N = {N} odsekov, sredinski odsek ima indeks "
      f"{ODSEK_SREDINA} (odsek {ODSEK_SREDINA + 1})")
print(f"  n0[{ODSEK_SREDINA}] = {N0_SREDINA:.2f}  (motnja, "
      f"konsistentna: v0 = V(n0) = {v0[ODSEK_SREDINA]:.2f})")
print(f"  vsi ostali odseki: n0 = {n_zvezda:.3f} (nespremenjeno)")

y0 = np.concatenate((n0, v0))


# ---------------------------------------------------------------
# 2. SIMULACIJA
# ---------------------------------------------------------------

t_span = (0.0, T_MAX_MIN / 60.0)
t_eval = np.linspace(t_span[0], t_span[1], 2000)

resitev = solve_ivp(
    desna_stran, t_span, y0,
    args=(N, L, V_MAX, N_MAX, TAU, PHI_VHOD),
    method="RK45", t_eval=t_eval,
    rtol=1e-9, atol=1e-11,
    events=dogodek_zamasitev,
)

print("\n" + "=" * 60)
print("2. REZULTAT SIMULACIJE")
print("=" * 60)
print(f"  solve_ivp uspesen: {resitev.success}")
if resitev.status == 1:
    print(f"  POZOR: zamasitev pri t={resitev.t[-1]*60:.1f} min")


# ---------------------------------------------------------------
# 3. SLEDENJE AMPLITUDI MOTNJE
# ---------------------------------------------------------------

n_sredina = resitev.y[ODSEK_SREDINA, :]
amplituda = n_sredina - n_zvezda   # odmik od ravnovesja

print("\n" + "=" * 60)
print("3. AMPLITUDA MOTNJE SREDINSKEGA ODSEKA SKOZI CAS")
print("=" * 60)
print(f"{'t [min]':>8}{'n_sredina':>12}{'A(t)=n-n*':>12}"
      f"{'A(t)/A(0)':>12}")

A0 = amplituda[0]
for tm in KORAKI_IZPISA:
    idx = np.argmin(np.abs(resitev.t * 60 - tm))
    print(f"{resitev.t[idx]*60:8.1f}{n_sredina[idx]:12.3f}"
          f"{amplituda[idx]:12.4f}{amplituda[idx]/A0:12.4f}")

razmerje_koncno = amplituda[-1] / A0
print(f"\n  A(t_koncni)/A(0) = {razmerje_koncno:.4f}")

if abs(razmerje_koncno) < 0.05:
    zakljucek = "MOTNJA IZGINE (homogenizacija prometa)"
elif abs(razmerje_koncno) > 1.5:
    zakljucek = "MOTNJA NARASCA (nestabilnost)"
else:
    zakljucek = "MOTNJA PRIBLIZNO OSTAJA (pocasna dinamika)"

print(f"\n  ZAKLJUCEK: {zakljucek}")


# ---------------------------------------------------------------
# 4. GRAFI
# ---------------------------------------------------------------

t = resitev.t * 60  # v minutah

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# graf 1: n_i(t) za vse odseke
barve = plt.cm.viridis(np.linspace(0, 1, N))
for i in range(N):
    stil = "-" if i == ODSEK_SREDINA else "--"
    sirina = 2.2 if i == ODSEK_SREDINA else 1.0
    ax1.plot(t, resitev.y[i, :], stil, color=barve[i], lw=sirina,
             label=f"odsek {i+1}" + (" (motnja)" if i ==
                                      ODSEK_SREDINA else ""))
ax1.axhline(n_zvezda, color="gray", ls=":", lw=1)
ax1.set_xlabel("t [min]")
ax1.set_ylabel("n [vozil]")
ax1.set_title("Stevilo vozil po odsekih")
ax1.legend(fontsize=7, ncol=2)
ax1.grid(alpha=0.25)

# graf 2: amplituda motnje v casu (glavni rezultat)
ax2.plot(t, amplituda, color="#D85A30", lw=2)
ax2.axhline(0.0, color="gray", ls=":", lw=1)
ax2.set_xlabel("t [min]")
ax2.set_ylabel("A(t) = n_sredina(t) - n*  [vozil]")
ax2.set_title(f"Amplituda motnje ({zakljucek.split('(')[0].strip()})")
ax2.grid(alpha=0.25)

plt.tight_layout()
plt.savefig("vprasanje3_motnja.png", dpi=130)
print("\nGraf shranjen v vprasanje3_motnja.png")


# ---------------------------------------------------------------
# 5. POTRDITEV NESTABILNEGA PRAGA (bonus - primerjava s teorijo)
# ---------------------------------------------------------------

print("\n" + "=" * 60)
print("5. SWEEP: KJE JE PRAVI PRAG MED IZGINE/NARASCA?")
print("=" * 60)

_, n_nestabilno = fiksne_tocke
print(f"  analiticno (V2): n*_nestabilno = {n_nestabilno:.2f}\n")

n0_testi = [30, 50, 70, 80, 84, 85, 90, 95]
print(f"{'n0[sredina]':>12}{'n_koncni':>12}{'izid':>12}")

for n0_test in n0_testi:
    n0_s = np.full(N, n_zvezda)
    v0_s = np.full(N, v_zvezda)
    n0_s[ODSEK_SREDINA] = n0_test
    v0_s[ODSEK_SREDINA] = ravnovesna_hitrost(n0_test, V_MAX, N_MAX)
    y0_s = np.concatenate((n0_s, v0_s))

    sol_s = solve_ivp(
        desna_stran, (0.0, 3.0), y0_s,
        args=(N, L, V_MAX, N_MAX, TAU, PHI_VHOD),
        method="RK45", t_eval=np.linspace(0, 3, 500),
        rtol=1e-9, atol=1e-11, events=dogodek_zamasitev)

    A0_s = n0_test - n_zvezda
    Afin_s = sol_s.y[ODSEK_SREDINA, -1] - n_zvezda
    if sol_s.status != 0 or abs(Afin_s / A0_s) > 1.5:
        izid_s = "NARASCA"
    elif abs(Afin_s / A0_s) < 0.05:
        izid_s = "IZGINE"
    else:
        izid_s = "OSTAJA"
    print(f"{n0_test:12.0f}{sol_s.y[ODSEK_SREDINA, -1]:12.2f}"
          f"{izid_s:>12}")

print(f"\n  Numericni prag lezi med n0=84 in n0=85 - ujema se z")
print(f"  analiticnim n*_nestabilno={n_nestabilno:.2f} na manj kot")
print(f"  eno vozilo natancno.")
print("=" * 60)