"""
Slike 3, 4 in 5 porocila.

Slika 3: casovni potek motenega odseka (n, v proti V(n), tokova).
Slika 4: prostorsko-casovni diagram gostote za oba izida.
Slika 5: prag stabilnosti - najvecja motnja, ki se se razblini,
         v odvisnosti od vhodnega toka.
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

PHI_REF = 1500.0     # voz/h, referencni vhodni tok
T_MAX = 6.0          # h, trajanje simulacij


# ---------------------------------------------------------------
# SLIKA 3: CASOVNI POTEK MOTENEGA ODSEKA
# ---------------------------------------------------------------

def slika_dinamika(par, ime="slika3_dinamika.pdf"):
    """Trije panelni prikaz mehanizma za dva razlicna izida motnje."""
    par_r = dict(par)
    par_r["phi_0"] = PHI_REF
    N = int(par_r["N"])
    i_sred = N // 2

    y0, n_stab, n_nestab = pr.homogeno_ravnovesje(par_r)
    print(f"SLIKA 3: phi_0={PHI_REF:.0f}, n_stab={n_stab:.1f}, "
          f"n_nestab={n_nestab:.1f}")

    scenariji = [
        ("razblini se", 1100.0, ZELENA),
        ("preraste v zastoj", 1250.0, ORANZNA),
    ]

    fig, osi = plt.subplots(3, 1, figsize=(7.4, 8.2), sharex=True)

    for oznaka, n_mot, barva in scenariji:
        y = pr.dodaj_motnjo(y0, n_mot, par_r)
        sol = pr.poganjaj(y, par_r, T_MAX)
        izid, razmerje = pr.izid_motnje(sol, n_stab, i_sred)
        print(f"  motnja n={n_mot:.0f} -> {izid} "
              f"(razmerje {razmerje:.3f}, "
              f"konec pri t={sol.t[-1]*60:.0f} min)")

        t = sol.t * 60
        n_i = sol.y[i_sred, :]
        v_i = sol.y[N + i_sred, :]
        V_i = pr.ravnovesna_hitrost(n_i, par_r)
        phi_vhod = (sol.y[i_sred - 1, :] / par_r["L"]) * \
            sol.y[N + i_sred - 1, :]
        phi_izhod = (n_i / par_r["L"]) * v_i

        osi[0].plot(t, n_i, color=barva, lw=1.9, label=oznaka)
        osi[1].plot(t, v_i, color=barva, lw=1.9,
                    label=f"$v$ ({oznaka})")
        osi[1].plot(t, V_i, color=barva, lw=1.2, ls="--",
                    label=f"$V(n)$ ({oznaka})")
        osi[2].plot(t, phi_vhod, color=barva, lw=1.2, ls="--",
                    label=f"$\\Phi_{{\\rm vhod}}$ ({oznaka})")
        osi[2].plot(t, phi_izhod, color=barva, lw=1.9,
                    label=f"$\\Phi_{{\\rm izhod}}$ ({oznaka})")

    osi[0].axhline(n_stab, color="gray", ls=":", lw=1)
    osi[0].axhline(n_nestab, color="black", ls="-.", lw=1.1)
    osi[0].text(T_MAX * 60 * 0.62, n_nestab * 1.03,
                f"$n^*_{{\\rm nestab}}={n_nestab:.0f}$", fontsize=8.5)
    osi[0].text(T_MAX * 60 * 0.62, n_stab * 1.15,
                f"$n^*_{{\\rm stab}}={n_stab:.0f}$", fontsize=8.5)
    osi[0].set_ylabel("$n_i$ [vozil]")
    osi[0].set_title("Stevilo vozil na motenem odseku")
    osi[0].legend(fontsize=8.5, loc="center right")

    osi[1].set_ylabel("hitrost [km/h]")
    osi[1].set_title("Dejanska in ravnovesna hitrost")
    osi[1].legend(fontsize=7.5, ncol=2)

    osi[2].axhline(PHI_REF, color="gray", ls=":", lw=1)
    osi[2].set_xlabel("$t$ [min]")
    osi[2].set_ylabel("$\\Phi$ [voz/h]")
    osi[2].set_title("Vhodni in izhodni tok motenega odseka")
    osi[2].legend(fontsize=7.5, ncol=2)

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()


# ---------------------------------------------------------------
# SLIKA 4: PROSTORSKO-CASOVNI DIAGRAM
# ---------------------------------------------------------------

def slika_prostor_cas(par, ime="slika4_prostor_cas.pdf"):
    """Gostota n_i(t) kot barvna mapa za oba izida motnje."""
    par_r = dict(par)
    par_r["phi_0"] = PHI_REF
    par_r["N"] = 15
    N = int(par_r["N"])
    i_sred = N // 2

    y0, n_stab, n_nestab = pr.homogeno_ravnovesje(par_r)
    scenariji = [("motnja se razblini", 1100.0),
                 ("motnja preraste v zastoj", 1250.0)]

    fig, osi = plt.subplots(1, 2, figsize=(11, 4.2))

    for ax, (naslov, n_mot) in zip(osi, scenariji):
        y = pr.dodaj_motnjo(y0, n_mot, par_r)
        sol = pr.poganjaj(y, par_r, T_MAX, nt_izpis=600)
        n_polje = sol.y[:N, :]

        slika = ax.imshow(
            n_polje, aspect="auto", origin="lower", cmap="inferno",
            extent=[0, sol.t[-1] * 60, 0.5, N + 0.5],
            vmin=n_stab * 0.9, vmax=pr.n_zastoja(par_r))
        ax.set_xlabel("$t$ [min]")
        ax.set_ylabel("odsek $i$")
        ax.set_title(naslov, fontsize=10)
        ax.grid(False)
        fig.colorbar(slika, ax=ax, label="$n_i$ [vozil]")

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()
    print(f"\nSLIKA 4: N={N} odsekov, koncni cas do "
          f"{T_MAX*60:.0f} min")


# ---------------------------------------------------------------
# SLIKA 5: PRAG STABILNOSTI
# ---------------------------------------------------------------

def kriticna_motnja(phi_0, par, t_max=T_MAX, tol=5.0):
    """Poisce najvecjo motnjo, ki se se razblini, z bisekcijo.

    Bisekcijo uporabimo enako kot pri iskanju nicel na vajah, le da
    je "funkcija" tu binarni izid simulacije (razblini se / preraste).

    Vrne:
        (n_kriticni, n_stab, n_nestab) ali None, ce ni ravnovesja
    """
    par_l = dict(par)
    par_l["phi_0"] = phi_0
    N = int(par_l["N"])
    i_sred = N // 2

    stanje = pr.homogeno_ravnovesje(par_l)
    if stanje is None:
        return None
    y0, n_stab, n_nestab = stanje

    spodaj = n_stab
    zgoraj = pr.n_zastoja(par_l) * 0.999

    def preraste(n_mot):
        y = pr.dodaj_motnjo(y0, n_mot, par_l)
        sol = pr.poganjaj(y, par_l, t_max, nt_izpis=400)
        izid, _ = pr.izid_motnje(sol, n_stab, i_sred)
        return izid != "IZGINE"

    if not preraste(zgoraj):
        return zgoraj, n_stab, n_nestab

    while zgoraj - spodaj > tol:
        sredina = 0.5 * (spodaj + zgoraj)
        if preraste(sredina):
            zgoraj = sredina
        else:
            spodaj = sredina

    return spodaj, n_stab, n_nestab


def slika_prag(par, ime="slika5_prag.pdf"):
    """Kriticna motnja v odvisnosti od phi_0, za vec vrednosti beta."""
    _, _, phi_max = pr.kapaciteta(par)
    phiji = np.linspace(400.0, 0.985 * phi_max, 14)
    betaji = [(0.0, MODRA, "o"), (0.5, ZELENA, "s"),
              (1.0, ORANZNA, "^")]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    print("\nSLIKA 5: kriticna motnja (bisekcija, natancnost 5 vozil)")
    print(f"{'phi_0':>8}{'phi/phi_max':>13}{'n*_nestab':>12}"
          f"{'beta=0':>10}{'beta=0.5':>10}{'beta=1':>10}")

    rezultati = {b: [] for b, _, _ in betaji}
    n_nestab_seznam = []

    for phi in phiji:
        vrstica = []
        for beta, _, _ in betaji:
            par_b = dict(par)
            par_b["beta"] = beta
            izid = kriticna_motnja(phi, par_b)
            n_krit, n_stab, n_nestab = izid
            rezultati[beta].append(n_krit)
            vrstica.append(n_krit)
        n_nestab_seznam.append(n_nestab)
        print(f"{phi:8.0f}{phi/phi_max:13.3f}{n_nestab:12.0f}"
              f"{vrstica[0]:10.0f}{vrstica[1]:10.0f}"
              f"{vrstica[2]:10.0f}")

    ax.plot(phiji / phi_max, n_nestab_seznam, "-", color="gray",
            lw=1.4, label="$n^*_{\\rm nestab}$ (analiticno)")
    for beta, barva, znak in betaji:
        ax.plot(phiji / phi_max, rezultati[beta], znak + "-",
                color=barva, lw=1.7, ms=5,
                label=f"$\\beta={beta:g}$ (simulacija)")

    ax.set_xlabel("$\\Phi_0 / \\Phi_{\\max}$")
    ax.set_ylabel("kritična motnja $n_{\\rm krit}$ [vozil]")
    ax.set_title("Največja motnja, ki se še razblini")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()

    return phiji, rezultati, phi_max


if __name__ == "__main__":
    slika_dinamika(pr.PAR)
    slika_prostor_cas(pr.PAR)
    slika_prag(pr.PAR)