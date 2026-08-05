"""Z enim zagonom generira vse slike za porocilo."""

from pathlib import Path
import sys
import traceback

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import promet as pr
import slike_beta
import slike_dinamika
import slike_model


MAPA_SLIK = Path(__file__).resolve().parent / "slike"


def nastavi_slog() -> None:
    """Nastavi vecje in bolje berljive oznake grafov."""
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13,
        "legend.title_fontsize": 13,
        "figure.titlesize": 18,
        "lines.linewidth": 2.3,
        "lines.markersize": 8,
        "axes.linewidth": 1.2,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def preveri_funkcijo(
    modul,
    ime_funkcije: str,
) -> None:
    """Preveri, ali modul vsebuje zahtevano funkcijo."""
    if not hasattr(modul, ime_funkcije):
        raise AttributeError(
            f"Datoteka {modul.__file__} ne vsebuje funkcije "
            f"{ime_funkcije}()."
        )


def generiraj(
    stevilka: int,
    opis: str,
    funkcija,
    ime_datoteke: str,
) -> None:
    """Generira eno sliko in preveri izhodno datoteko."""
    pot = MAPA_SLIK / ime_datoteke

    print()
    print("=" * 70)
    print(f"Slika {stevilka}: {opis}")
    print(f"Izhod: {pot}")
    print("=" * 70)

    nastavi_slog()

    funkcija(
        pr.PAR,
        ime=str(pot),
    )

    if not pot.exists():
        raise RuntimeError(
            f"Slika ni bila ustvarjena: {pot}"
        )

    velikost_kb = pot.stat().st_size / 1024.0

    print(
        f"Ustvarjeno: {pot.name} "
        f"({velikost_kb:.1f} kB)"
    )


def main() -> None:
    """Generira vse slike porocila."""
    MAPA_SLIK.mkdir(
        parents=True,
        exist_ok=True,
    )

    nastavi_slog()

    print("Uporabljeni moduli:")
    print(f"  promet:          {pr.__file__}")
    print(f"  slike_model:     {slike_model.__file__}")
    print(f"  slike_dinamika:  {slike_dinamika.__file__}")
    print(f"  slike_beta:      {slike_beta.__file__}")

    preveri_funkcijo(
        slike_model,
        "slika_fundamentalni_diagram",
    )
    preveri_funkcijo(
        slike_model,
        "slika_konvergenca",
    )
    preveri_funkcijo(
        slike_dinamika,
        "slika_dinamika",
    )
    preveri_funkcijo(
        slike_dinamika,
        "slika_prostor_cas",
    )
    preveri_funkcijo(
        slike_dinamika,
        "slika_prag",
    )
    preveri_funkcijo(
        slike_beta,
        "slika_beta",
    )

    generiraj(
        1,
        "Fundamentalni diagram",
        slike_model.slika_fundamentalni_diagram,
        "slika1_fundamentalni.pdf",
    )

    generiraj(
        2,
        "Konvergenca Eulerjeve metode in RK4",
        slike_model.slika_konvergenca,
        "slika2_konvergenca.pdf",
    )

    generiraj(
        3,
        "Casovni razvoj motenega odseka",
        slike_dinamika.slika_dinamika,
        "slika3_dinamika.pdf",
    )

    generiraj(
        4,
        "Prostorsko-casovni diagram",
        slike_dinamika.slika_prostor_cas,
        "slika4_prostor_cas.pdf",
    )

    generiraj(
        5,
        "Prag stabilnosti",
        slike_dinamika.slika_prag,
        "slika5_prag.pdf",
    )

    generiraj(
        6,
        "Vpliv voznikovega predvidevanja",
        slike_beta.slika_beta,
        "slika6_beta.pdf",
    )

    print()
    print("=" * 70)
    print("Vse slike so bile uspesno ustvarjene.")
    print(f"Mapa: {MAPA_SLIK}")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except (
        AttributeError,
        ImportError,
        RuntimeError,
        ValueError,
    ) as napaka:
        print()
        print("GENERIRANJE NI USPELO")
        print(str(napaka))
        print()
        traceback.print_exc()
        sys.exit(1)