"""
Model prometnega toka na N zaporednih odsekih avtoceste.

Ravnovesna hitrost NI predpisana ad hoc, ampak izpeljana iz pravila
varne voznje: voznik ohranja casovni razmik tau_h do vozila pred sabo,
pri cemer je razmik vecji pri hitri voznji (2 s) in manjsi v pocasni
koloni (1 s).

Modul vsebuje:
    - ravnovesno hitrost V(n) in fundamentalni diagram Phi_ravn(n)
    - analiticno kapaciteto in numericno iskanje fiksnih tock
    - desno stran sistema ODE (kontinuitetna enacba + relaksacija)
    - resevalnike iz vaj (solver, euler_explicit_step, rk4_step)

Vse kolicine so v enotah: dolzina [km], hitrost [km/h], cas [h],
tok [vozil/h].
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ---------------------------------------------------------------
# PRIVZETI PARAMETRI
# ---------------------------------------------------------------

PAR = {
    "N": 9,                  # stevilo odsekov
    "L": 10.0,               # km, dolzina enega odseka
    "v_max": 120.0,          # km/h, omejitev hitrosti
    "l_avto": 0.0045,        # km, povprecna dolzina vozila (4.5 m)
    "tau_prosti": 2.0 / 3600,   # h, casovni razmik pri v_max (2 s)
    "tau_kolona": 1.0 / 3600,   # h, casovni razmik pri v = 0 (1 s)
    "tau_plus": 30.0 / 3600,    # h, relaksacijski cas pospesevanja
    "tau_minus": 10.0 / 3600,   # h, relaksacijski cas zaviranja
    "beta": 0.0,             # stopnja predvidevanja (0 = brez)
    "k": 1,                  # koliko odsekov naprej voznik gleda
    "phi_0": 1000.0,         # voz/h, vhodni tok pred prvim odsekom
}


# ---------------------------------------------------------------
# RAVNOVESNA HITROST IZ PRAVILA SLEDENJA
# ---------------------------------------------------------------

def casovni_razmik(v, par):
    """Casovni razmik tau_h(v), ki ga voznik ohranja pri hitrosti v.

    Linearna interpolacija med razmikom v koloni (v = 0) in razmikom
    pri najvecji hitrosti:

        tau_h(v) = tau_kolona + (tau_prosti - tau_kolona) * v / v_max

    Parametri:
        v : hitrost [km/h], skalar ali array
        par : slovar parametrov

    Vrne:
        tau_h [h]
    """
    delta = par["tau_prosti"] - par["tau_kolona"]
    return par["tau_kolona"] + delta * v / par["v_max"]


def potrebni_prostor(v, par):
    """Prostor, ki ga zasede eno vozilo pri hitrosti v.

        s(v) = l_avto + v * tau_h(v)

    Vrne:
        s [km]
    """
    return par["l_avto"] + v * casovni_razmik(v, par)


def ravnovesna_hitrost(n, par):
    """Ravnovesna hitrost V(n) za dano stevilo vozil v odseku.

    Izhajamo iz pogoja, da je razpolozljiv prostor na vozilo L/n
    natanko enak prostoru, ki ga pravilo sledenja zahteva:

        L / n = l_avto + v * tau_h(v)

    Ker je tau_h linearna funkcija v, je to kvadratna enacba za v:

        A v^2 + B v + C = 0
        A = (tau_prosti - tau_kolona) / v_max
        B = tau_kolona
        C = l_avto - L / n

    Vzamemo pozitivni koren in ga omejimo z v_max (na prazni cesti
    voznika ne omejuje vozilo pred njim, ampak omejitev hitrosti)
    ter z nic (pri n >= n_max vozila stojijo).

    Parametri:
        n : stevilo vozil, skalar ali array
        par : slovar parametrov

    Vrne:
        V(n) [km/h], enake oblike kot n
    """
    n = np.asarray(n, dtype=float)
    L = par["L"]

    with np.errstate(divide="ignore", invalid="ignore"):
        prostor = np.where(n > 1e-12, L / np.maximum(n, 1e-12), np.inf)

    A = (par["tau_prosti"] - par["tau_kolona"]) / par["v_max"]
    B = par["tau_kolona"]
    C = par["l_avto"] - prostor

    diskriminanta = np.maximum(B**2 - 4.0 * A * C, 0.0)
    v = (-B + np.sqrt(diskriminanta)) / (2.0 * A)

    v = np.clip(v, 0.0, par["v_max"])
    return np.where(np.isfinite(prostor), v, par["v_max"])


def ravnovesni_tok(n, par):
    """Fundamentalni diagram: Phi_ravn(n) = (n / L) * V(n)."""
    return (np.asarray(n, dtype=float) / par["L"]) * \
        ravnovesna_hitrost(n, par)


# ---------------------------------------------------------------
# ANALITICNE ZNACILNE TOCKE
# ---------------------------------------------------------------

def n_zastoja(par):
    """Najvecje mozno stevilo vozil (vozila stojijo, v = 0).

        n_zastoj = L / l_avto
    """
    return par["L"] / par["l_avto"]


def n_prostega_toka(par):
    """Stevilo vozil, pri katerem se konca obmocje prostega toka.

    Do te gostote voznika omejuje le v_max, nad njo pa vozilo pred
    njim:  n_prosti = L / s(v_max).
    """
    return par["L"] / potrebni_prostor(par["v_max"], par)


def kapaciteta(par):
    """Analiticna kapaciteta odseka (vrh fundamentalnega diagrama).

    Na zgoscenem delu velja n = L / s(v), torej

        Phi(v) = (n/L) * v = v / s(v).

    Odvajamo po v in izenacimo z nic. Cleni s tau_kolona se okrajsajo
    in ostane preprost pogoj

        l_avto = (tau_prosti - tau_kolona) * v^2 / v_max,

    od koder sledi hitrost pri kapaciteti

        v_kap = sqrt(l_avto * v_max / (tau_prosti - tau_kolona)).

    Vrne:
        (v_kap [km/h], n_kap [vozil], Phi_max [voz/h])
    """
    delta = par["tau_prosti"] - par["tau_kolona"]
    v_kap = np.sqrt(par["l_avto"] * par["v_max"] / delta)
    v_kap = min(v_kap, par["v_max"])

    s_kap = potrebni_prostor(v_kap, par)
    n_kap = par["L"] / s_kap
    phi_max = v_kap / s_kap

    return v_kap, n_kap, phi_max


def poisci_fiksne_tocke(phi_0, par):
    """Poisce n*, kjer velja Phi_ravn(n*) = phi_0.

    Fundamentalni diagram je enoten grb: narasca do n_kap in nato
    pada do n_zastoj. Ce je phi_0 pod kapaciteto, ima enacba dve
    resitvi, ki ju poiscemo z bisekcijo (scipy.optimize.brentq),
    loceno na levi in desni veji.

    Parametri:
        phi_0 : vhodni tok [voz/h]
        par : slovar parametrov

    Vrne:
        (n_stabilno, n_nestabilno) ali None, ce phi_0 > Phi_max

    Primer:
        >>> n_s, n_ns = poisci_fiksne_tocke(1000.0, PAR)
    """
    _, n_kap, phi_max = kapaciteta(par)
    if phi_0 > phi_max:
        return None
    if phi_0 <= 0.0:
        return (0.0, n_zastoja(par))

    def razlika(n):
        return ravnovesni_tok(n, par) - phi_0

    n_stab = brentq(razlika, 1e-9, n_kap, xtol=1e-10)
    n_nestab = brentq(razlika, n_kap, n_zastoja(par) - 1e-9,
                      xtol=1e-10)
    return (n_stab, n_nestab)


# ---------------------------------------------------------------
# DINAMIKA
# ---------------------------------------------------------------

def efektivna_hitrost(n, par):
    """Efektivna zelena hitrost z upostevanjem predvidevanja.

        V_i^eff = V(n_i) - beta * max(0, V(n_i) - V(n_{i+k}))

    Voznik znizuje svojo zeleno hitrost, ce k odsekov naprej
    pricakuje gnec. Za zadnjih k odsekov predvidevanja ni (robni
    pogoj), zato je tam V_i^eff = V(n_i).
    """
    V = ravnovesna_hitrost(n, par)
    beta = par["beta"]
    if beta == 0.0:
        return V

    k = int(par["k"])
    N = n.shape[0]
    V_naprej = np.empty(N)
    if k >= N:
        V_naprej[:] = V
    else:
        V_naprej[:-k] = V[k:]
        V_naprej[-k:] = V[-k:]

    return V - beta * np.maximum(0.0, V - V_naprej)


def desna_stran(t, y, par):
    """Desna stran sistema ODE: y_dot = f(t, y).

    Stanje y je 1D vektor dolzine 2N:
        y = [n_1, ..., n_N, v_1, ..., v_N]

    Enacbi:
        n_dot_i = Phi_{i-1} - Phi_i,   Phi_i = (n_i / L) * v_i
        v_dot_i = (V_i^eff - v_i) / tau_pm

    kjer je tau_pm = tau_plus pri pospesevanju in tau_minus pri
    zaviranju (tau_plus > tau_minus: voznik zavre hitreje, kot
    pospesi).

    Parametri:
        t : cas [h] (model ga eksplicitno ne rabi)
        y : stanje, oblike (2N,)
        par : slovar parametrov

    Vrne:
        y_dot, oblike (2N,)
    """
    N = int(par["N"])
    n = y[:N]
    v = y[N:]

    Phi = (n / par["L"]) * v
    Phi_vhod = np.concatenate(([par["phi_0"]], Phi[:-1]))
    n_dot = Phi_vhod - Phi

    V_eff = efektivna_hitrost(n, par)
    tau = np.where(v < V_eff, par["tau_plus"], par["tau_minus"])
    v_dot = (V_eff - v) / tau

    return np.concatenate((n_dot, v_dot))


def dogodek_zamasitev(t, y, par):
    """Event za solve_ivp: sprozi se, ko odsek doseze n_zastoj."""
    N = int(par["N"])
    return float(np.min(n_zastoja(par) - y[:N]))


dogodek_zamasitev.terminal = True
dogodek_zamasitev.direction = -1


# ---------------------------------------------------------------
# RESEVALNIKI IZ VAJ
# ---------------------------------------------------------------

def euler_explicit_step(f, t, y, h, *arg):
    """En korak eksplicitne Eulerjeve metode (iz vaj).

        y_{n+1} = y_n + h * f(t_n, y_n)
    """
    return y + h * f(t, y, *arg)


def rk4_step(f, t, y, h, *arg):
    """En korak metode Runge-Kutta 4. reda (iz vaj).

        y_{n+1} = y_n + h/6 * (k1 + 2 k2 + 2 k3 + k4)
    """
    k1 = f(t, y, *arg)
    k2 = f(t + h / 2, y + h / 2 * k1, *arg)
    k3 = f(t + h / 2, y + h / 2 * k2, *arg)
    k4 = f(t + h, y + h * k3, *arg)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def solver(f, t_span, y0, nt, stepfun, *arg):
    """Splosni resevalnik ODE s fiksnim korakom (iz vaj).

    Parametri:
        f : funkcija f(t, y, *arg) -> y_dot
        t_span : (t0, tf)
        y0 : zacetno stanje
        nt : stevilo casovnih korakov
        stepfun : euler_explicit_step ali rk4_step
        *arg : dodatni argumenti za f

    Vrne:
        slovar {"t": ..., "y": ...}, kjer je y oblike (len(y0), nt+1)
    """
    t0, tf = t_span
    t_values = np.linspace(t0, tf, nt + 1)
    h = (tf - t0) / nt
    y0 = np.atleast_1d(y0)

    y_values = np.zeros((y0.shape[0], nt + 1))
    y_values[:, 0] = y0

    for k in range(nt):
        y_values[:, k + 1] = np.array(
            stepfun(f, t_values[k], y_values[:, k], h, *arg))

    return {"t": t_values, "y": y_values}


# ---------------------------------------------------------------
# POMOZNE FUNKCIJE ZA EKSPERIMENTE
# ---------------------------------------------------------------

def homogeno_ravnovesje(par):
    """Zacetno stanje, kjer so vsi odseki v ravnovesju pri phi_0.

    Vrne:
        (y0, n_stab, n_nestab) ali None, ce ravnovesja ni.
    """
    tocke = poisci_fiksne_tocke(par["phi_0"], par)
    if tocke is None:
        return None
    n_stab, n_nestab = tocke
    N = int(par["N"])

    n0 = np.full(N, n_stab)
    v0 = np.full(N, ravnovesna_hitrost(n_stab, par))
    return np.concatenate((n0, v0)), n_stab, n_nestab


def dodaj_motnjo(y0, n_motnja, par, indeks=None):
    """Doda kontrolirano motnjo na en odsek.

    Motnja je FIZIKALNO KONSISTENTNA: hkrati z n nastavimo tudi
    v = V(n), sicer bi odsek podedoval neustrezno hitrost in bi se
    zacetno obnasal nefizikalno.

    Parametri:
        y0 : homogeno zacetno stanje, oblike (2N,)
        n_motnja : ciljno stevilo vozil motenega odseka
        par : slovar parametrov
        indeks : indeks odseka (privzeto sredinski)

    Vrne:
        novo zacetno stanje y0 (kopija)
    """
    N = int(par["N"])
    if indeks is None:
        indeks = N // 2

    y = y0.copy()
    n_motnja = min(n_motnja, n_zastoja(par) * 0.999)
    y[indeks] = n_motnja
    y[N + indeks] = ravnovesna_hitrost(n_motnja, par)
    return y


def poganjaj(y0, par, t_max_h, nt_izpis=2000):
    """Pozene simulacijo s solve_ivp (RK45, adaptiven korak).

    Vrne objekt, ki ga vrne solve_ivp.
    """
    return solve_ivp(
        desna_stran, (0.0, t_max_h), y0, args=(par,),
        method="RK45", t_eval=np.linspace(0.0, t_max_h, nt_izpis),
        rtol=1e-9, atol=1e-11, events=dogodek_zamasitev)


def izid_motnje(sol, n_stab, indeks, prag_izgine=0.05,
                prag_narasca=1.5):
    """Klasificira izid motnje na podlagi koncne amplitude.

    A(t) = n_i(t) - n_stab. Primerjamo |A(konec)| / |A(0)|:
        < prag_izgine   -> "IZGINE"
        > prag_narasca  -> "NARASCA"
        vmes            -> "OSTAJA"
    Ce se je sprozil event (zamasitev), je izid vedno "NARASCA".
    """
    A = sol.y[indeks, :] - n_stab
    if abs(A[0]) < 1e-12:
        return "IZGINE", 0.0
    razmerje = abs(A[-1] / A[0])
    if sol.status == 1 or razmerje > prag_narasca:
        return "NARASCA", razmerje
    if razmerje < prag_izgine:
        return "IZGINE", razmerje
    return "OSTAJA", razmerje


if __name__ == "__main__":
    v_kap, n_kap, phi_max = kapaciteta(PAR)
    print("ZNACILNE TOCKE MODELA")
    print(f"  n_prosti (konec prostega toka) = "
          f"{n_prostega_toka(PAR):8.1f} vozil")
    print(f"  v_kap (hitrost pri kapaciteti) = {v_kap:8.1f} km/h")
    print(f"  n_kap (gostota pri kapaciteti) = {n_kap:8.1f} vozil")
    print(f"  Phi_max (kapaciteta)           = {phi_max:8.1f} voz/h")
    print(f"  n_zastoj (vozila stojijo)      = "
          f"{n_zastoja(PAR):8.1f} vozil")