"""
Slika 6 porocila: vloga voznikovega predvidevanja beta.

Levi panel: kriticna motnja v odvisnosti od beta pri vec razlicnih
obremenitvah ceste - predvidevanje pri zmerni obremenitvi pomaga,
pri obremenitvi blizu kapacitete pa skodi.
Desni panel: casovni potek pri visoki obremenitvi, ki pokaze
mehanizem skodljivosti (prezgodnje zaviranje znizuje izhodni tok).
"""

import numpy as np
import matplotlib.pyplot as plt

import promet as pr
from slike_dinamika import kriticna_motnja


plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 130,
})

BETAJI = [0.0, 0.25, 0.5, 0.75, 1.0]
OBREMENITVE = [0.60, 0.75, 0.85, 0.90, 0.95]


def slika_beta(par, ime="slika6_beta.pdf"):
    """Kriticna motnja v odvisnosti od beta za vec obremenitev."""
    _, _, phi_max = pr.kapaciteta(par)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    barve = plt.cm.viridis(np.linspace(0.05, 0.9, len(OBREMENITVE)))

    print("SLIKA 6: kriticna motnja [vozil]")
    glava = f"{'Phi_0/Phi_max':>14}"
    for b in BETAJI:
        glava += f"{'b=' + str(b):>9}"
    print(glava)

    for frakcija, barva in zip(OBREMENITVE, barve):
        phi_0 = frakcija * phi_max
        kriticne = []
        for beta in BETAJI:
            par_b = dict(par)
            par_b["beta"] = beta
            n_krit, _, _ = kriticna_motnja(phi_0, par_b)
            kriticne.append(n_krit)

        vrstica = f"{frakcija:14.2f}"
        for k in kriticne:
            vrstica += f"{k:9.0f}"
        print(vrstica)

        ax1.plot(BETAJI, kriticne, "o-", color=barva, lw=1.8, ms=5,
                 label=f"$\\Phi_0={frakcija:.2f}\\,\\Phi_{{\\max}}$")

    ax1.set_xlabel("$\\beta$")
    ax1.set_ylabel("kritična motnja $n_{\\rm krit}$ [vozil]")
    ax1.set_title("Vpliv predvidevanja pri različnih obremenitvah")
    ax1.legend(fontsize=8.5)

    # desni panel: mehanizem pri visoki obremenitvi
    par_v = dict(par)
    par_v["phi_0"] = 0.95 * phi_max
    N = int(par_v["N"])
    i_sred = N // 2

    y0, n_stab, n_nestab = pr.homogeno_ravnovesje(par_v)
    n_motnja = 500.0
    print(f"\n  desni panel: Phi_0=0.95 Phi_max="
          f"{par_v['phi_0']:.0f}, motnja n={n_motnja:.0f}, "
          f"n_stab={n_stab:.0f}")

    for beta, barva in zip([0.0, 1.0], ["#1F4E79", "#D85A30"]):
        par_b = dict(par_v)
        par_b["beta"] = beta
        y = pr.dodaj_motnjo(y0, n_motnja, par_b)
        sol = pr.poganjaj(y, par_b, 4.0)
        izid, razmerje = pr.izid_motnje(sol, n_stab, i_sred)
        print(f"    beta={beta:g}: {izid} (razmerje {razmerje:.3f})")

        ax2.plot(sol.t * 60, sol.y[i_sred, :], color=barva, lw=1.9,
                 label=f"$\\beta={beta:g}$ ({izid.lower()})")

    ax2.axhline(n_stab, color="gray", ls=":", lw=1)
    ax2.axhline(n_nestab, color="black", ls="-.", lw=1.1)
    ax2.text(120, n_nestab * 1.04,
             f"$n^*_{{\\rm nestab}}={n_nestab:.0f}$", fontsize=8.5)
    ax2.set_xlabel("$t$ [min]")
    ax2.set_ylabel("$n_i$ motenega odseka [vozil]")
    ax2.set_title("Mehanizem pri $\\Phi_0=0{,}95\\,\\Phi_{\\max}$")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(ime)
    plt.close()


if __name__ == "__main__":
    slika_beta(pr.PAR)