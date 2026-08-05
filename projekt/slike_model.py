"""
Sliki 1 in 2 porocila.

Slika 1: ravnovesna hitrost V(n) in fundamentalni diagram Phi_ravn(n),
         izpeljana iz pravila casovnega razmika sledenja.
Slika 2: primerjava konvergence eksplicitne Eulerjeve metode in
         metode RK4 (obe iz vaj) proti referencni resitvi.
"""

import numpy as np
import matplotlib.pyplot as plt

import promet as pr


plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 130,
})

MODRA = "#1F4E79"
ORANZNA = "#D85A30"
ZELENA = "#4A7B28"


# ---------------------------------------------------------------
# SLIKA 1: FUNDAMENTALNI DIAGRAM
# ---------------------------------------------------------------

def slika_fundamentalni_diagram(par, ime="slika1_fundamentalni.pdf"):
    """Narise V(n) in Phi_ravn(n) z oznacenimi znacilnimi tockami."""
    n_zastoj = pr.n_zastoja(par)
    n_prosti = pr.n_prostega_toka(par)
    v_kap, n_kap, phi_max = pr.kapaciteta(par)

    n = np.linspace(1.0, n_zastoj, 2000)
    V = pr.ravnovesna_hitrost(n, par)
    Phi = pr.ravnovesni_tok(n, par)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    ax1.plot(n, V, color=MODRA, lw=2)
    ax1.axvline(n_prosti, color="gray", ls=":", lw=1)
    ax1.axvline(n_kap, color=ORANZNA, ls="--", lw=1.2)
    ax1.annotate(f"$n_{{\\rm prosti}}={n_prosti:.0f}$",
                 xy=(n_prosti, par["v_max"]), xytext=(320, 108),
                 fontsize=9,
                 arrowprops=dict(arrowstyle="->", lw=0.8,
                                 color="gray"))
    ax1.annotate(f"$n_{{\\rm kap}}={n_kap:.0f}$",
                 xy=(n_kap, v_kap), xytext=(800, 70), fontsize=9,
                 arrowprops=dict(arrowstyle="->", lw=0.8,
                                 color=ORANZNA))
    ax1.set_xlabel("$n$ [vozil]")
    ax1.set_ylabel("$V(n)$ [km/h]")
    ax1.set_title("Ravnovesna hitrost")
    ax1.set_xlim(0, n_zastoj)
    ax1.set_ylim(0, 1.05 * par["v_max"])

    ax2.plot(n, Phi, color=MODRA, lw=2)
    ax2.axvline(n_prosti, color="gray", ls=":", lw=1)
    ax2.plot(n_kap, phi_max, "o", color=ORANZNA, ms=8, zorder=5)
    ax2.annotate(
        f"$\\Phi_{{\\max}}={phi_max:.0f}$ voz/h\n"
        f"pri $n_{{\\rm kap}}={n_kap:.0f}$",
        xy=(n_kap, phi_max), xytext=(900, 1750), fontsize=9,
        arrowprops=dict(arrowstyle="->", lw=0.8, color=ORANZNA))
    ax2.set_xlabel("$n$ [vozil]")
    ax2.set_ylabel("$\\Phi_{\\rm ravn}(n)$ [voz/h]")
    ax2.set_title("Fundamentalni diagram")
    ax2.set_xlim(0, n_zastoj)
    ax2.set_ylim(0, 1.12 * phi_max)

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()

    print("SLIKA 1 - znacilne tocke:")
    print(f"  n_prosti = {n_prosti:.1f} vozil")
    print(f"  v_kap    = {v_kap:.2f} km/h")
    print(f"  n_kap    = {n_kap:.1f} vozil")
    print(f"  Phi_max  = {phi_max:.1f} voz/h")
    print(f"  n_zastoj = {n_zastoj:.1f} vozil")
    return phi_max


# ---------------------------------------------------------------
# SLIKA 2: KONVERGENCA EULER / RK4
# ---------------------------------------------------------------

def slika_konvergenca(par, ime="slika2_konvergenca.pdf"):
    """Primerja Euler in RK4 (iz vaj) proti referencni resitvi.

    Konvergenco merimo pri simetricnem tau_+ = tau_-, ker je pri
    asimetricnem tau desna stran le odsekoma gladka (na meji
    v = V^eff se odvod skokovito spremeni).

    Levi panel: scenarij, pri katerem gostota prekoraci n_prosti,
    kjer ima V(n) prelom (odvod ni zvezen) - RK4 tam izgubi svoj
    formalni cetrti red.
    Desni panel: scenarij v celoti nad prelomom, kjer je V(n)
    gladka in RK4 doseze pricakovani cetrti red.
    """
    nt_seznam = np.array([200, 400, 800, 1600, 3200])
    h_seznam = 1.0 / nt_seznam
    h_meja = 2.0 * par["tau_plus"] * 3600

    def izmeri(phi_0, n_motnja):
        par_sim = dict(par)
        par_sim["tau_minus"] = par_sim["tau_plus"]
        par_sim["phi_0"] = phi_0

        y0, _, _ = pr.homogeno_ravnovesje(par_sim)
        y0 = pr.dodaj_motnjo(y0, n_motnja, par_sim)

        referenca = pr.solver(pr.desna_stran, (0.0, 1.0), y0,
                              20_000, pr.rk4_step, par_sim)
        y_ref = referenca["y"][:, -1]

        nap_e, nap_r = [], []
        for nt in nt_seznam:
            sol_e = pr.solver(pr.desna_stran, (0.0, 1.0), y0, nt,
                              pr.euler_explicit_step, par_sim)
            sol_r = pr.solver(pr.desna_stran, (0.0, 1.0), y0, nt,
                              pr.rk4_step, par_sim)
            nap_e.append(np.max(np.abs(sol_e["y"][:, -1] - y_ref)))
            nap_r.append(np.max(np.abs(sol_r["y"][:, -1] - y_ref)))
        return np.array(nap_e), np.array(nap_r)

    # levi panel prekoraci prelom pri n_prosti, desni ne
    nap_e1, nap_r1 = izmeri(1500.0, 600.0)
    nap_e2, nap_r2 = izmeri(2000.0, 450.0)

    fig, osi = plt.subplots(1, 2, figsize=(11, 4.2))
    naslovi = ["z prelomom ($n$ prečka $n_{\\rm prosti}$)",
               "brez preloma ($n > n_{\\rm prosti}$)"]
    podatki = [(nap_e1, nap_r1), (nap_e2, nap_r2)]

    for ax, naslov, (nap_e, nap_r) in zip(osi, naslovi, podatki):
        red_e = np.polyfit(np.log(h_seznam), np.log(nap_e), 1)[0]
        red_r = np.polyfit(np.log(h_seznam[:3]),
                           np.log(nap_r[:3]), 1)[0]

        h_s = h_seznam * 3600
        ax.loglog(h_s, nap_e, "o-", color=ORANZNA, lw=1.8, ms=6,
                  label=f"Euler (red {red_e:.2f})")
        ax.loglog(h_s, nap_r, "s-", color=MODRA, lw=1.8, ms=6,
                  label=f"RK4 (red {red_r:.2f})")
        ax.loglog(h_s, nap_e[0] * (h_s / h_s[0]), ":",
                  color="gray", lw=1.2, label="$\\mathcal{O}(h)$")
        ax.loglog(h_s, nap_r[0] * (h_s / h_s[0])**4, "--",
                  color="gray", lw=1.2, label="$\\mathcal{O}(h^4)$")
        ax.axvline(h_meja, color=ZELENA, ls="-.", lw=1.2,
                   label=f"$h=2\\tau={h_meja:.0f}$ s")

        ax.set_xlabel("$h$ [s]")
        ax.set_title(naslov, fontsize=10)
        ax.legend(fontsize=8, loc="lower right")

        print(f"\nSLIKA 2 ({naslov}):")
        print(f"{'h [s]':>10}{'Euler':>14}{'RK4':>14}")
        for h, ee, er in zip(h_s, nap_e, nap_r):
            print(f"{h:10.2f}{ee:14.3e}{er:14.3e}")
        print(f"  izmerjeni red: Euler {red_e:.2f}, RK4 {red_r:.2f}")

    osi[0].set_ylabel("največja absolutna napaka pri $t=1$ h")

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()


if __name__ == "__main__":
    slika_fundamentalni_diagram(pr.PAR)
    slika_konvergenca(pr.PAR)