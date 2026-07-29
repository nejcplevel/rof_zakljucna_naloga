"""
Interaktivni simulator prometnega toka na N zaporednih odsekih ceste.

Model (zakljucna naloga ROF):
    Phi_i     = (n_i / L) * v_i                     tok na izhodu odseka i
    n_dot_i   = Phi_{i-1} - Phi_i                   kontinuitetna enacba
    V(n)      = v_max * (1 - n / n_max)             ravnovesna hitrost
    V_i^eff   = V(n_i) - beta * max(0, V(n_i) - V(n_{i+k}))
    v_dot_i   = (V_i^eff - v_i) / tau_pm
    tau_pm    = tau_plus  ce v_i < V_i^eff  (pospesevanje, pocasnejse)
                tau_minus ce v_i > V_i^eff  (zaviranje, hitrejse)

Robna pogoja:
    - pred odsekom 1 predpisemo vhodni tok phi_0
    - za odsek N ni predvidevanja, torej V_N^eff = V(n_N)

Resevanje: scipy.integrate.solve_ivp (RK45 z adaptivnim korakom).
Integracija se ustavi (event), ko kateri koli odsek doseze n_max -
to je fizikalna meja modela, ne numericna napaka.

Uporaba:
    python simulator_prometa.py

Zahteva interaktivni matplotlib backend (TkAgg / Qt). V Jupyter
notebooku pozeni "%matplotlib widget" ali "%matplotlib qt" pred uvozom.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button, TextBox
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------
# KONFIGURACIJA - vse privzete vrednosti in meje na enem mestu
# ---------------------------------------------------------------------

N_MAX_ODSEKOV = 5           # najvecje stevilo odsekov v vmesniku
DOLZINA_AVTA = 4.5          # m, povprecna dolzina vozila

PRIVZETO = {
    "N": 3,                 # stevilo odsekov
    "L_m": 400.0,           # m, dolzina enega odseka
    "v_max": 130.0,         # km/h, hitrost pri praznem odseku
    "varnostna_m": 30.0,    # m, fiksna varnostna razdalja
    "tau_plus_s": 30.0,     # s, relaksacijski cas pri pospesevanju
    "tau_minus_s": 10.0,    # s, relaksacijski cas pri zaviranju
    "beta": 0.0,            # 0 = brez predvidevanja voznika
    "k": 1,                 # koliko odsekov naprej voznik gleda
    "phi_0": 480.0,         # voz/h, vhodni tok pred prvim odsekom
    "t_max_min": 60.0,      # min, trajanje simulacije
    "korakov": 12,          # stevilo vrstic v izpisani tabeli
}

MEJE = {
    "L_m": (100.0, 2000.0),
    "v_max": (50.0, 200.0),
    "varnostna_m": (5.0, 80.0),
    "tau_plus_s": (2.0, 300.0),
    "tau_minus_s": (1.0, 150.0),
    "beta": (0.0, 1.0),
    "phi_0": (0.0, 3000.0),
    "t_max_min": (5.0, 300.0),
    "korakov": (5, 40),
}

BARVE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]


# ---------------------------------------------------------------------
# FIZIKA MODELA
# ---------------------------------------------------------------------

def izracunaj_n_max(L_km, varnostna_m):
    """Najvecje stevilo vozil v odseku pri dani varnostni razdalji.

    Predpostavka: vsako vozilo zasede svojo dolzino plus fiksno
    varnostno razdaljo (neodvisno od hitrosti).

    Parametri:
        L_km : dolzina odseka [km]
        varnostna_m : varnostna razdalja med vozili [m]

    Vrne:
        n_max [stevilo vozil]
    """
    prostor_na_vozilo = DOLZINA_AVTA + varnostna_m
    return (L_km * 1000.0) / prostor_na_vozilo


def ravnovesna_hitrost(n, v_max, n_max):
    """Ravnovesna hitrost V(n) = v_max * (1 - n / n_max).

    Deluje elementno na celoten array n (numpy broadcasting).
    """
    return v_max * (1.0 - n / n_max)


def efektivna_hitrost(n, v_max, n_max, beta, k):
    """Efektivna zeljena hitrost V_i^eff z upostevanjem predvidevanja.

        V_i^eff = V(n_i) - beta * max(0, V(n_i) - V(n_{i+k}))

    Voznik znizuje svojo zeljeno hitrost, ce k odsekov naprej pricakuje
    gnec. Za zadnjih k odsekov predvidevanja ni (robni pogoj), zato je
    tam V_i^eff = V(n_i).

    Parametri:
        n : array stevil vozil po odsekih, oblike (N,)
        v_max, n_max : parametra funkcije V(n)
        beta : stopnja predvidevanja, 0 = brez
        k : koliko odsekov naprej voznik gleda

    Vrne:
        V_eff, oblike (N,)
    """
    V = ravnovesna_hitrost(n, v_max, n_max)

    if beta == 0.0:
        return V

    N = n.shape[0]
    V_naprej = np.empty(N)

    if k >= N:
        V_naprej[:] = V
    else:
        V_naprej[:-k] = V[k:]
        V_naprej[-k:] = V[-k:]      # zadnji odseki: brez predvidevanja

    return V - beta * np.maximum(0.0, V - V_naprej)


def desna_stran(t, y, N, L, v_max, n_max, tau_p, tau_m, beta, k, phi_0):
    """Desna stran sistema ODE: y_dot = f(t, y).

    Stanje y je 1D vektor dolzine 2N:
        y = [n_1, ..., n_N, v_1, ..., v_N]

    Parametri:
        t : cas [h] (model ga eksplicitno ne rabi, solver ga poda)
        y : stanje, oblike (2N,)
        N : stevilo odsekov
        L : dolzina odseka [km]
        v_max, n_max : parametra V(n)
        tau_p, tau_m : relaksacijska casa [h] pri pospesevanju/zaviranju
        beta, k : parametra predvidevanja
        phi_0 : vhodni tok pred prvim odsekom [voz/h]

    Vrne:
        y_dot, oblike (2N,)
    """
    n = y[:N]
    v = y[N:]

    V_eff = efektivna_hitrost(n, v_max, n_max, beta, k)

    Phi = (n / L) * v
    Phi_vhod = np.concatenate(([phi_0], Phi[:-1]))

    n_dot = Phi_vhod - Phi

    tau = np.where(v < V_eff, tau_p, tau_m)
    v_dot = (V_eff - v) / tau

    return np.concatenate((n_dot, v_dot))


def dogodek_zamasitev(t, y, N, L, v_max, n_max, tau_p, tau_m,
                      beta, k, phi_0):
    """Event za solve_ivp: sprozi se, ko kateri koli n_i doseze n_max.

    Vrne najmanjso razdaljo do zamasitve; ko ta prekorci niclo navzdol,
    solve_ivp ustavi integracijo.
    """
    return float(np.min(n_max - y[:N]))


dogodek_zamasitev.terminal = True
dogodek_zamasitev.direction = -1


# ---------------------------------------------------------------------
# ANALIZA (brez integracije)
# ---------------------------------------------------------------------

def kapaciteta(L, v_max, n_max):
    """Najvecji mozni ravnovesni tok odseka (vrh fundamentalnega diagrama).

        Phi_max = n_max * v_max / (4 * L)   pri n = n_max / 2
    """
    return n_max * v_max / (4.0 * L)


def poisci_ravnovesja(phi_0, L, v_max, n_max):
    """Resitvi enacbe (n/L) * V(n) = phi_0.

    Vrne (n_stabilno, n_nestabilno) ali None, ce phi_0 presega
    kapaciteto odseka in ravnovesja sploh ni.
    """
    a = v_max / (L * n_max)
    b = -v_max / L
    c = phi_0

    D = b ** 2 - 4.0 * a * c
    if D < 0.0:
        return None

    n1 = (-b - np.sqrt(D)) / (2.0 * a)
    n2 = (-b + np.sqrt(D)) / (2.0 * a)
    return (min(n1, n2), max(n1, n2))


def ravnovesni_tok(n, L, v_max, n_max):
    """Fundamentalni diagram: Phi_ravn(n) = (n/L) * V(n)."""
    return (n / L) * ravnovesna_hitrost(n, v_max, n_max)


# ---------------------------------------------------------------------
# SIMULACIJA
# ---------------------------------------------------------------------

def simuliraj(par, n0, v0):
    """Pozene solve_ivp za dane parametre in zacetne pogoje.

    Parametri:
        par : slovar parametrov (glej PRIVZETO), v fizikalnih enotah
              kot jih poda vmesnik (L v m, tau v s, t_max v min)
        n0 : array zacetnih stevil vozil, oblike (N,)
        v0 : array zacetnih hitrosti, oblike (N,)

    Vrne:
        (resitev, izvedeni) kjer je izvedeni slovar izpeljanih kolicin
        (L v km, n_max, Phi_max, ravnovesji ...)

    Primer:
        sol, izv = simuliraj(PRIVZETO, np.array([2., 5., 6.]),
                             np.array([125., 90., 40.]))
    """
    N = int(par["N"])
    L = par["L_m"] / 1000.0
    n_max = izracunaj_n_max(L, par["varnostna_m"])
    tau_p = par["tau_plus_s"] / 3600.0
    tau_m = par["tau_minus_s"] / 3600.0
    t_span = (0.0, par["t_max_min"] / 60.0)

    y0 = np.concatenate((n0[:N], v0[:N]))
    t_eval = np.linspace(t_span[0], t_span[1], 600)

    args = (N, L, par["v_max"], n_max, tau_p, tau_m,
            par["beta"], int(par["k"]), par["phi_0"])

    resitev = solve_ivp(
        desna_stran, t_span, y0, args=args,
        method="RK45", t_eval=t_eval,
        rtol=1e-8, atol=1e-10,
        events=dogodek_zamasitev,
    )

    izvedeni = {
        "L": L,
        "n_max": n_max,
        "Phi_max": kapaciteta(L, par["v_max"], n_max),
        "ravnovesji": poisci_ravnovesja(par["phi_0"], L,
                                        par["v_max"], n_max),
        "N": N,
    }
    return resitev, izvedeni


def izpisi_tabelo(resitev, izvedeni, par):
    """Izpise prvih 'korakov' vrstic resitve v terminal.

    Dve tabeli: (1) n_i in v_i po odsekih, (2) tokovi Phi_0 .. Phi_N.
    """
    N = izvedeni["N"]
    L = izvedeni["L"]
    m = min(int(par["korakov"]), resitev.t.shape[0])

    print("\n" + "=" * 70)
    print("TABELA 1 - stevilo vozil in hitrosti")
    glava = f"{'k':>4}{'t[min]':>9}"
    for i in range(N):
        glava += f"{'n' + str(i + 1):>8}"
    for i in range(N):
        glava += f"{'v' + str(i + 1):>8}"
    print(glava)

    for k in range(m):
        vrstica = f"{k:4d}{resitev.t[k] * 60:9.3f}"
        for i in range(N):
            vrstica += f"{resitev.y[i, k]:8.3f}"
        for i in range(N):
            vrstica += f"{resitev.y[N + i, k]:8.2f}"
        print(vrstica)

    print("\nTABELA 2 - tokovi [voz/h]")
    glava = f"{'k':>4}{'t[min]':>9}{'Phi_0':>9}"
    for i in range(N):
        glava += f"{'Phi_' + str(i + 1):>9}"
    print(glava)

    for k in range(m):
        n_k = resitev.y[:N, k]
        v_k = resitev.y[N:, k]
        Phi = (n_k / L) * v_k
        vrstica = f"{k:4d}{resitev.t[k] * 60:9.3f}{par['phi_0']:9.1f}"
        for i in range(N):
            vrstica += f"{Phi[i]:9.1f}"
        print(vrstica)
    print("=" * 70)


# ---------------------------------------------------------------------
# INTERAKTIVNI VMESNIK
# ---------------------------------------------------------------------

class SimulatorGUI:
    """Interaktivno okno: drsniki + vnosna polja + stirje grafi.

    Grafi:
        1. n_i(t)  - stevilo vozil po odsekih
        2. v_i(t)  - hitrosti po odsekih
        3. Phi_i(t) - tokovi, vkljucno s Phi_0
        4. fundamentalni diagram s trajektorijami v ravnini (n, Phi)
    """

    def __init__(self):
        self.par = dict(PRIVZETO)
        self.n0 = np.array([2.0, 5.0, 6.0, 3.0, 3.0])
        self.v0 = np.array([125.0, 90.0, 40.0, 100.0, 100.0])
        self._posodabljam = False
        self.resitev = None

        self.fig = plt.figure(figsize=(15.5, 8.8))
        self.fig.canvas.manager.set_window_title(
            "Simulator prometnega toka - ROF")

        self._zgradi_grafe()
        self._zgradi_kontrole()
        self.pozeni(None)

    # -- postavitev -----------------------------------------------

    def _zgradi_grafe(self):
        """Ustvari stiri osi na desni strani okna."""
        self.ax_n = self.fig.add_axes([0.31, 0.57, 0.31, 0.36])
        self.ax_v = self.fig.add_axes([0.67, 0.57, 0.31, 0.36])
        self.ax_phi = self.fig.add_axes([0.31, 0.08, 0.31, 0.36])
        self.ax_fd = self.fig.add_axes([0.67, 0.08, 0.31, 0.36])

    def _drsnik(self, y, ime, kljuc, korak=None, celo=False):
        """Pomozna metoda za postavitev enega drsnika."""
        os = self.fig.add_axes([0.09, y, 0.16, 0.022])
        lo, hi = MEJE[kljuc]
        s = Slider(os, ime, lo, hi, valinit=self.par[kljuc],
                   valstep=korak, color="#4a7ebb")
        s.label.set_fontsize(8)
        s.valtext.set_fontsize(8)
        s.on_changed(lambda val, kl=kljuc: self._nastavi(kl, val, celo))
        return s

    def _zgradi_kontrole(self):
        """Ustvari vse drsnike, vnosna polja in gumbe."""
        y = 0.93
        d = 0.037

        os_n = self.fig.add_axes([0.09, y, 0.16, 0.022])
        self.s_N = Slider(os_n, "N odsekov", 1, N_MAX_ODSEKOV,
                          valinit=self.par["N"], valstep=1,
                          color="#333333")
        self.s_N.label.set_fontsize(8)
        self.s_N.valtext.set_fontsize(8)
        self.s_N.on_changed(self._spremeni_N)
        y -= d

        self.s_L = self._drsnik(y, "L [m]", "L_m"); y -= d
        self.s_vmax = self._drsnik(y, "v_max [km/h]", "v_max"); y -= d
        self.s_var = self._drsnik(y, "varn. razd. [m]", "varnostna_m")
        y -= d
        self.s_tp = self._drsnik(y, "tau+ [s]", "tau_plus_s"); y -= d
        self.s_tm = self._drsnik(y, "tau- [s]", "tau_minus_s"); y -= d
        self.s_beta = self._drsnik(y, "beta", "beta"); y -= d

        os_k = self.fig.add_axes([0.09, y, 0.16, 0.022])
        self.s_k = Slider(os_k, "k (naprej)", 1, 3,
                          valinit=self.par["k"], valstep=1,
                          color="#4a7ebb")
        self.s_k.label.set_fontsize(8)
        self.s_k.valtext.set_fontsize(8)
        self.s_k.on_changed(lambda v: self._nastavi("k", v, True))
        y -= d

        self.s_phi = self._drsnik(y, "phi_0 [voz/h]", "phi_0"); y -= d
        self.s_tmax = self._drsnik(y, "t_max [min]", "t_max_min")
        y -= d
        self.s_kor = self._drsnik(y, "vrstic tabele", "korakov",
                                  korak=1, celo=True)
        y -= 1.7 * d

        # -- zacetni pogoji: izbira odseka + drsnika + rocni vnos --
        os_i = self.fig.add_axes([0.09, y, 0.16, 0.022])
        self.s_odsek = Slider(os_i, "odsek", 1, self.par["N"],
                              valinit=1, valstep=1, color="#8c564b")
        self.s_odsek.label.set_fontsize(8)
        self.s_odsek.valtext.set_fontsize(8)
        self.s_odsek.on_changed(self._izberi_odsek)
        y -= d

        n_max0 = izracunaj_n_max(self.par["L_m"] / 1000.0,
                                 self.par["varnostna_m"])
        os_n0 = self.fig.add_axes([0.09, y, 0.16, 0.022])
        self.s_n0 = Slider(os_n0, "n0 odseka", 0.0, n_max0,
                           valinit=self.n0[0], color="#8c564b")
        self.s_n0.label.set_fontsize(8)
        self.s_n0.valtext.set_fontsize(8)
        self.s_n0.on_changed(self._nastavi_n0)
        y -= d

        os_v0 = self.fig.add_axes([0.09, y, 0.16, 0.022])
        self.s_v0 = Slider(os_v0, "v0 odseka", 0.0, self.par["v_max"],
                           valinit=self.v0[0], color="#8c564b")
        self.s_v0.label.set_fontsize(8)
        self.s_v0.valtext.set_fontsize(8)
        self.s_v0.on_changed(self._nastavi_v0)
        y -= 1.5 * d

        os_tn = self.fig.add_axes([0.10, y, 0.15, 0.026])
        self.t_n0 = TextBox(os_tn, "n0 ", initial=self._niz(self.n0))
        self.t_n0.label.set_fontsize(8)
        self.t_n0.on_submit(self._vnesi_n0)
        y -= 1.3 * d

        os_tv = self.fig.add_axes([0.10, y, 0.15, 0.026])
        self.t_v0 = TextBox(os_tv, "v0 ", initial=self._niz(self.v0))
        self.t_v0.label.set_fontsize(8)
        self.t_v0.on_submit(self._vnesi_v0)
        y -= 1.9 * d

        os_b1 = self.fig.add_axes([0.02, y, 0.10, 0.032])
        self.b_run = Button(os_b1, "Pozeni", color="#c8e6c9")
        self.b_run.label.set_fontsize(9)
        self.b_run.on_clicked(self.pozeni)

        os_b2 = self.fig.add_axes([0.135, y, 0.115, 0.032])
        self.b_csv = Button(os_b2, "Shrani CSV", color="#e0e0e0")
        self.b_csv.label.set_fontsize(9)
        self.b_csv.on_clicked(self.shrani_csv)

        self.os_info = self.fig.add_axes([0.02, 0.015, 0.245, 0.075])
        self.os_info.axis("off")
        self.txt_info = self.os_info.text(
            0.0, 1.0, "", fontsize=7.5, family="monospace",
            va="top", ha="left")

    # -- pomozne metode -------------------------------------------

    @staticmethod
    def _niz(polje):
        """Pretvori array v niz, locen z vejicami."""
        return ", ".join(f"{x:g}" for x in polje)

    def _nastavi(self, kljuc, vrednost, celo=False):
        """Zapise vrednost drsnika v slovar parametrov."""
        self.par[kljuc] = int(vrednost) if celo else float(vrednost)

        if kljuc in ("L_m", "varnostna_m"):
            n_max = izracunaj_n_max(self.par["L_m"] / 1000.0,
                                    self.par["varnostna_m"])
            self.s_n0.valmax = n_max
            self.s_n0.ax.set_xlim(0.0, n_max)
        if kljuc == "v_max":
            self.s_v0.valmax = self.par["v_max"]
            self.s_v0.ax.set_xlim(0.0, self.par["v_max"])

    def _spremeni_N(self, val):
        """Ob spremembi stevila odsekov popravi obseg izbire odseka."""
        self.par["N"] = int(val)
        self.s_odsek.valmax = self.par["N"]
        self.s_odsek.ax.set_xlim(1, max(self.par["N"], 1.001))
        if self.s_odsek.val > self.par["N"]:
            self.s_odsek.set_val(self.par["N"])

    def _izberi_odsek(self, val):
        """Ob izbiri odseka osvezi drsnika n0 in v0 na njegove vrednosti."""
        i = int(val) - 1
        self._posodabljam = True
        self.s_n0.set_val(self.n0[i])
        self.s_v0.set_val(self.v0[i])
        self._posodabljam = False

    def _nastavi_n0(self, val):
        """Drsnik n0 spremeni zacetno stevilo vozil izbranega odseka."""
        if self._posodabljam:
            return
        self.n0[int(self.s_odsek.val) - 1] = float(val)
        self.t_n0.set_val(self._niz(self.n0[:self.par["N"]]))

    def _nastavi_v0(self, val):
        """Drsnik v0 spremeni zacetno hitrost izbranega odseka."""
        if self._posodabljam:
            return
        self.v0[int(self.s_odsek.val) - 1] = float(val)
        self.t_v0.set_val(self._niz(self.v0[:self.par["N"]]))

    def _razclen(self, besedilo):
        """Pretvori niz stevil, locenih z vejicami, v numpy array."""
        try:
            return np.array([float(x) for x in besedilo.split(",")])
        except ValueError:
            return None

    def _vnesi_n0(self, besedilo):
        """Rocni vnos celotnega vektorja n0."""
        polje = self._razclen(besedilo)
        if polje is not None:
            self.n0[:polje.shape[0]] = polje

    def _vnesi_v0(self, besedilo):
        """Rocni vnos celotnega vektorja v0."""
        polje = self._razclen(besedilo)
        if polje is not None:
            self.v0[:polje.shape[0]] = polje

    # -- glavna akcija --------------------------------------------

    def pozeni(self, dogodek):
        """Pozene simulacijo, osvezi grafe in izpise tabelo."""
        self.resitev, self.izvedeni = simuliraj(
            self.par, self.n0, self.v0)
        self._narisi()
        izpisi_tabelo(self.resitev, self.izvedeni, self.par)

    def shrani_csv(self, dogodek):
        """Shrani trenutno resitev v CSV (t, n_i, v_i, Phi_i)."""
        if self.resitev is None:
            return

        N = self.izvedeni["N"]
        L = self.izvedeni["L"]
        t = self.resitev.t * 60.0
        n = self.resitev.y[:N, :]
        v = self.resitev.y[N:, :]
        Phi = (n / L) * v

        podatki = np.vstack([t, n, v, Phi]).T
        glava = ["t_min"]
        glava += [f"n_{i + 1}" for i in range(N)]
        glava += [f"v_{i + 1}" for i in range(N)]
        glava += [f"Phi_{i + 1}" for i in range(N)]

        np.savetxt("simulacija.csv", podatki, delimiter=",",
                   header=",".join(glava), comments="", fmt="%.6f")
        print("\nShranjeno v simulacija.csv")

    # -- risanje ---------------------------------------------------

    def _narisi(self):
        """Osvezi vse stiri grafe in informacijski blok."""
        sol = self.resitev
        izv = self.izvedeni
        N = izv["N"]
        L = izv["L"]
        n_max = izv["n_max"]

        t = sol.t * 60.0
        n = sol.y[:N, :]
        v = sol.y[N:, :]
        Phi = (n / L) * v

        for os in (self.ax_n, self.ax_v, self.ax_phi, self.ax_fd):
            os.clear()

        # 1. stevilo vozil
        for i in range(N):
            self.ax_n.plot(t, n[i], color=BARVE[i], lw=1.6,
                           label=f"odsek {i + 1}")
        self.ax_n.axhline(n_max, color="gray", ls=":", lw=1)
        if izv["ravnovesji"] is not None:
            self.ax_n.axhline(izv["ravnovesji"][0], color="green",
                              ls="--", lw=1, alpha=0.6)
            if izv["ravnovesji"][1] < n_max:
                self.ax_n.axhline(izv["ravnovesji"][1], color="red",
                                  ls="--", lw=1, alpha=0.6)
        self.ax_n.set_xlabel("t [min]", fontsize=9)
        self.ax_n.set_ylabel("n [vozil]", fontsize=9)
        self.ax_n.set_title("Stevilo vozil po odsekih", fontsize=10)
        self.ax_n.legend(fontsize=7, ncol=2)
        self.ax_n.grid(alpha=0.25)

        # 2. hitrosti
        for i in range(N):
            self.ax_v.plot(t, v[i], color=BARVE[i], lw=1.6,
                           label=f"odsek {i + 1}")
        self.ax_v.axhline(self.par["v_max"], color="gray", ls=":", lw=1)
        self.ax_v.set_xlabel("t [min]", fontsize=9)
        self.ax_v.set_ylabel("v [km/h]", fontsize=9)
        self.ax_v.set_title("Hitrost po odsekih", fontsize=10)
        self.ax_v.legend(fontsize=7, ncol=2)
        self.ax_v.grid(alpha=0.25)

        # 3. tokovi
        self.ax_phi.plot(t, np.full_like(t, self.par["phi_0"]),
                         color="black", ls="--", lw=1.4,
                         label="Phi_0 (vhod)")
        for i in range(N):
            self.ax_phi.plot(t, Phi[i], color=BARVE[i], lw=1.6,
                             label=f"Phi_{i + 1}")
        self.ax_phi.axhline(izv["Phi_max"], color="red", ls=":", lw=1,
                            alpha=0.7)
        self.ax_phi.set_xlabel("t [min]", fontsize=9)
        self.ax_phi.set_ylabel("Phi [voz/h]", fontsize=9)
        self.ax_phi.set_title("Tokovi na mejah odsekov", fontsize=10)
        self.ax_phi.legend(fontsize=7, ncol=2)
        self.ax_phi.grid(alpha=0.25)

        # 4. fundamentalni diagram s trajektorijami
        n_os = np.linspace(0.0, n_max, 200)
        self.ax_fd.plot(n_os,
                        ravnovesni_tok(n_os, L, self.par["v_max"],
                                       n_max),
                        color="black", lw=1.6,
                        label="Phi_ravn(n)")
        self.ax_fd.axhline(self.par["phi_0"], color="black", ls="--",
                           lw=1.2, alpha=0.7)
        for i in range(N):
            self.ax_fd.plot(n[i], Phi[i], color=BARVE[i], lw=1.2,
                            alpha=0.8)
            self.ax_fd.plot(n[i, 0], Phi[i, 0], "o", color=BARVE[i],
                            ms=5)
            self.ax_fd.plot(n[i, -1], Phi[i, -1], "s", color=BARVE[i],
                            ms=5, mfc="white")
        self.ax_fd.set_xlabel("n [vozil]", fontsize=9)
        self.ax_fd.set_ylabel("Phi [voz/h]", fontsize=9)
        self.ax_fd.set_title(
            "Fundamentalni diagram (o = start, kvadrat = konec)",
            fontsize=10)
        self.ax_fd.legend(fontsize=7)
        self.ax_fd.grid(alpha=0.25)

        # informacijski blok
        if izv["ravnovesji"] is None:
            besedilo_r = "ravnovesja NI (phi_0 > Phi_max)"
        else:
            besedilo_r = (f"n* stab={izv['ravnovesji'][0]:.2f}  "
                          f"nestab={izv['ravnovesji'][1]:.2f}")

        if sol.status == 1:
            izid = f"ZAMASITEV pri t={sol.t[-1] * 60:.1f} min"
        else:
            izid = f"brez zamasitve (t={sol.t[-1] * 60:.0f} min)"

        self.txt_info.set_text(
            f"n_max   = {n_max:.2f} vozil\n"
            f"Phi_max = {izv['Phi_max']:.0f} voz/h\n"
            f"{besedilo_r}\n"
            f"{izid}   nfev={sol.nfev}")

        self.fig.canvas.draw_idle()


if __name__ == "__main__":
    gui = SimulatorGUI()
    plt.show()
