"""
Osnovni model prometa na N zaporednih odsekih ceste.

Prva, poenostavljena razlicica:
    - brez beta (predvidevanja voznika), torej V_i^eff = V(n_i)
    - en sam tau (brez asimetrije tau_+ / tau_-)
    - konstanten vhodni tok Phi_0

Stanje sistema je en sam vektor y dolzine 2N:
    y = [n_1, n_2, ..., n_N, v_1, v_2, ..., v_N]
tj. najprej vsa stevila vozil, nato vse hitrosti.
"""

import numpy as np
import matplotlib.pyplot as plt


def ravnovesna_hitrost(n, v_max, n_max):
    """Ravnovesna hitrost V(n) = v_max * (1 - n / n_max).

    Parametri:
        n : stevilo vozil v odseku (skalar ali np.array)
        v_max : hitrost pri praznem odseku (n=0)
        n_max : stevilo vozil pri popolnoma zasedenem odseku

    Vrne:
        V(n), enake oblike kot n
    """
    return v_max * (1.0 - n / n_max)


def desna_stran(t, y, N, L, v_max, n_max, tau, phi_0):
    """Desna stran sistema ODE: y_dot = f(t, y).

    Fizika:
        Phi_i = (n_i / L) * v_i                (tok na izhodu odseka i)
        n_dot_i = Phi_{i-1} - Phi_i             (kontinuitetna enacba)
        v_dot_i = (V(n_i) - v_i) / tau          (prilagajanje hitrosti)

    Parametri:
        t : trenutni cas (tu ga model ne rabi, a solver ga posreduje)
        y : stanje, oblike (2N,) = [n_1..n_N, v_1..v_N]
        N : stevilo odsekov
        L : dolzina odseka [km]
        v_max, n_max : parametra funkcije V(n)
        tau : relaksacijski cas voznika [h]
        phi_0 : vhodni tok pred prvim odsekom [voz/h]

    Vrne:
        y_dot, oblike (2N,)
    
    """
    
    n = y[:N]
    v = y[N:]

    Phi = (n / L) * v  # tok na izhodu vsakega odseka, oblike (N,)

    # tok, ki vstopa v vsak odsek: pred odsekom 1 je phi_0,
    # pred odsekom i (i>1) je izhodni tok odseka i-1
    Phi_vhod = np.concatenate(([phi_0], Phi[:-1]))

    n_dot = Phi_vhod - Phi
    v_dot = (ravnovesna_hitrost(n, v_max, n_max) - v) / tau

    return np.concatenate((n_dot, v_dot))


def euler_explicit_step(f, t, y, h, *arg):
    """En korak eksplicitne Eulerjeve metode: y_{k+1} = y_k + h*f(t,y_k)."""
    return y + h * f(t, y, *arg)


def solver(f, t_span, y0, nt, stepfun, *arg):
    """Splosni ODE resevalnik (glej vaje_rof).

    Parametri:
        f : funkcija f(t, y, *arg) -> y_dot
        t_span : (t0, tf)
        y0 : zacetno stanje, oblike (2N,)
        nt : stevilo casovnih korakov
        stepfun : euler_explicit_step ali rk4_step
        *arg : dodatni argumenti za f

    Vrne:
        slovar {"t": ..., "y": ...}, kjer je y oblike (2N, nt+1)
    """
    t0, tf = t_span
    t = np.linspace(t0, tf, nt + 1)
    h = (tf - t0) / nt
    y0 = np.atleast_1d(y0)

    y = np.zeros((y0.shape[0], nt + 1))
    y[:, 0] = y0

    for k in range(nt):
        y[:, k + 1] = stepfun(f, t[k], y[:, k], h, *arg)

    return {"t": t, "y": y}


if __name__ == "__main__":

    # --- parametri ceste (iz zvezka) ---
    N = 3
    L = 10.0        # km
    v_max = 120.0   # km/h
    n_max = 100.0   # vozil
    tau = 2.0 / 60  # h  (2 minuti)
    phi_0 = 100.0   # voz/h, konstanten vhodni tok

    # --- zacetno stanje: prvi trije odseki iz tvoje tabele ---
    n0 = np.array([10.0, 15.0, 40.0])
    v0 = np.array([100.0, 90.0, 40.0])
    y0 = np.concatenate((n0, v0))

    print("Zacetno stanje y0 (dolzina 2N =", y0.shape[0], "):")
    print("  n =", y0[:N])
    print("  v =", y0[N:])

    # --- casovna os: 2 uri, korak h ~ 3.6 s ---
    t_span = (0.0, 2.0)
    nt = 2000
    h = (t_span[1] - t_span[0]) / nt
    print(f"\nCasovni korak h = {h*3600:.2f} s")

    resitev = solver(
        desna_stran, t_span, y0, nt, euler_explicit_step,
        N, L, v_max, n_max, tau, phi_0,
    )

    # --- izpis prvih nekaj korakov, da vidimo kako y raste v casu ---
    print("\nPrvih 5 korakov (odsek 1 in odsek 3):")
    print(f"{'k':>4}{'t [min]':>8}{'n1':>8}{'v1':>8}{'n3':>8}{'v3':>8}")
    for k in range(20):
        tt = resitev["t"][k] * 60
        n1, n3 = resitev["y"][0, k], resitev["y"][2, k]
        v1, v3 = resitev["y"][3, k], resitev["y"][5, k]
        print(f"{k:4d}{tt:8.2f}{n1:8.2f}{v1:8.2f}{n3:8.2f}{v3:8.2f}")

    # --- graf ---
    t = resitev["t"] * 60  # v minutah
    n = resitev["y"][:N, :]
    v = resitev["y"][N:, :]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    for i in range(N):
        ax1.plot(t, n[i], label=f"odsek {i+1}")
        ax2.plot(t, v[i], label=f"odsek {i+1}")

    ax1.set_xlabel("t [min]")
    ax1.set_ylabel("n [vozil]")
    ax1.set_title("Stevilo vozil po odsekih")
    ax1.legend()

    ax2.set_xlabel("t [min]")
    ax2.set_ylabel("v [km/h]")
    ax2.set_title("Hitrost po odsekih")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("osnovni_model.png", dpi=120)
    print("\nGraf shranjen v osnovni_model.png")
    plt.show