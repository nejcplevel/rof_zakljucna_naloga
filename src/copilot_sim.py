"""Osnovna simulacija prometa z Eulerjevo metodo."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Globalni parametri prometnega modela.
DOLZINA_ODSEKA_KM = 10.0
MAKSIMALNA_HITROST_KMH = 120.0
MAKSIMALNO_STEVILO_VOZIL = 100.0

CAS_POSPESEVANJA_S = 10.0
CAS_ZAVIRANJA_S = 4.0

VHODNI_TOK_VOZIL_H = 100.0

CAS_SIMULACIJE_S = 300.0
CASOVNI_KORAK_S = 0.1

ZACETNO_STEVILO_VOZIL = np.array(
    [10.0, 15.0, 40.0, 50.0, 20.0]
)

ZACETNE_HITROSTI_KMH = np.array(
    [100.0, 90.0, 40.0, 20.0, 70.0]
)


def ravnovesna_hitrost(
    stevilo_vozil: np.ndarray,
) -> np.ndarray:
    """Izračuna ravnovesno hitrost V(n) za vsak odsek."""
    hitrosti_kmh = MAKSIMALNA_HITROST_KMH * (
        1.0
        - stevilo_vozil / MAKSIMALNO_STEVILO_VOZIL
    )

    return np.clip(
        hitrosti_kmh,
        0.0,
        MAKSIMALNA_HITROST_KMH,
    )


def prometni_tok(
    stevilo_vozil: np.ndarray,
    hitrosti_kmh: np.ndarray,
) -> np.ndarray:
    """Izračuna izhodni prometni tok vsakega odseka."""
    gostota_vozil = stevilo_vozil / DOLZINA_ODSEKA_KM

    return gostota_vozil * hitrosti_kmh


def izracunaj_odvode(
    stevilo_vozil: np.ndarray,
    hitrosti_kmh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Izračuna odvode števila vozil in hitrosti."""
    ravnovesne_hitrosti_kmh = ravnovesna_hitrost(
        stevilo_vozil
    )

    izhodni_tokovi = prometni_tok(
        stevilo_vozil,
        hitrosti_kmh,
    )

    vhodni_tokovi = np.empty_like(izhodni_tokovi)

    # Zunanji vhodni tok v prvi odsek.
    vhodni_tokovi[0] = VHODNI_TOK_VOZIL_H

    # Izhodni tok prejšnjega odseka je vhod naslednjega.
    vhodni_tokovi[1:] = izhodni_tokovi[:-1]

    # Kontinuitetna enačba:
    # dn_i/dt = vhodni_tok_i - izhodni_tok_i
    odvod_stevila_vozil = (
        vhodni_tokovi - izhodni_tokovi
    )

    cas_pospesevanja_h = CAS_POSPESEVANJA_S / 3600.0
    cas_zaviranja_h = CAS_ZAVIRANJA_S / 3600.0

    odzivni_casi_h = np.where(
        hitrosti_kmh < ravnovesne_hitrosti_kmh,
        cas_pospesevanja_h,
        cas_zaviranja_h,
    )

    # Enačba spreminjanja hitrosti:
    # dv_i/dt = (V(n_i) - v_i) / tau
    odvod_hitrosti = (
        ravnovesne_hitrosti_kmh - hitrosti_kmh
    ) / odzivni_casi_h

    return odvod_stevila_vozil, odvod_hitrosti


def simuliraj() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Izvede simulacijo z eksplicitno Eulerjevo metodo."""
    casovni_korak_h = CASOVNI_KORAK_S / 3600.0

    stevilo_korakov = int(
        CAS_SIMULACIJE_S / CASOVNI_KORAK_S
    )

    stevilo_odsekov = len(ZACETNO_STEVILO_VOZIL)

    casi_s = np.arange(stevilo_korakov + 1) * CASOVNI_KORAK_S

    zgodovina_vozil = np.zeros(
        (stevilo_korakov + 1, stevilo_odsekov)
    )

    zgodovina_hitrosti = np.zeros(
        (stevilo_korakov + 1, stevilo_odsekov)
    )

    zgodovina_vozil[0] = ZACETNO_STEVILO_VOZIL
    zgodovina_hitrosti[0] = ZACETNE_HITROSTI_KMH

    for korak in range(stevilo_korakov):
        trenutno_stevilo_vozil = zgodovina_vozil[korak]
        trenutne_hitrosti_kmh = zgodovina_hitrosti[korak]

        odvod_vozil, odvod_hitrosti = izracunaj_odvode(
            trenutno_stevilo_vozil,
            trenutne_hitrosti_kmh,
        )

        # Eulerjeva metoda:
        # novo = staro + casovni_korak * odvod
        novo_stevilo_vozil = (
            trenutno_stevilo_vozil
            + casovni_korak_h * odvod_vozil
        )

        nove_hitrosti_kmh = (
            trenutne_hitrosti_kmh
            + casovni_korak_h * odvod_hitrosti
        )

        zgodovina_vozil[korak + 1] = np.clip(
            novo_stevilo_vozil,
            0.0,
            MAKSIMALNO_STEVILO_VOZIL,
        )

        zgodovina_hitrosti[korak + 1] = np.clip(
            nove_hitrosti_kmh,
            0.0,
            MAKSIMALNA_HITROST_KMH,
        )

    return casi_s, zgodovina_vozil, zgodovina_hitrosti


def izpisi_zacetno_stanje() -> None:
    """Izpiše začetne vrednosti in odvode modela."""
    ravnovesne_hitrosti = ravnovesna_hitrost(
        ZACETNO_STEVILO_VOZIL
    )

    izhodni_tokovi = prometni_tok(
        ZACETNO_STEVILO_VOZIL,
        ZACETNE_HITROSTI_KMH,
    )

    vhodni_tokovi = np.empty_like(izhodni_tokovi)
    vhodni_tokovi[0] = VHODNI_TOK_VOZIL_H
    vhodni_tokovi[1:] = izhodni_tokovi[:-1]

    odvod_vozil, odvod_hitrosti = izracunaj_odvode(
        ZACETNO_STEVILO_VOZIL,
        ZACETNE_HITROSTI_KMH,
    )

    print("\nZAČETNO STANJE")
    print("-" * 74)

    print(
        f"{'Odsek':>6}"
        f"{'n_i':>10}"
        f"{'v_i':>12}"
        f"{'V(n_i)':>12}"
        f"{'Vhod':>12}"
        f"{'Izhod':>12}"
    )

    print("-" * 74)

    for indeks in range(len(ZACETNO_STEVILO_VOZIL)):
        print(
            f"{indeks + 1:>6}"
            f"{ZACETNO_STEVILO_VOZIL>10.2f}"
            f"{ZACETNE_HITROSTI_KMH>12.2f}"
            f"{ravnovesne_hitrosti>12.2f}"
            f"{vhodni_tokovi>12.2f}"
            f"{izhodni_tokovi>12.2f}"
        )

    print("-" * 74)
    print("Enote: hitrosti [km/h], tokovi [vozil/h]")
    print()
    print("Začetni odvodi števila vozil [vozil/h]:")
    print(odvod_vozil)
    print()
    print("Začetni odvodi hitrosti [(km/h)/h]:")
    print(odvod_hitrosti)


def izpisi_koncno_stanje(
    zgodovina_vozil: np.ndarray,
    zgodovina_hitrosti: np.ndarray,
) -> None:
    """Izpiše stanje ob koncu simulacije."""
    koncno_stevilo_vozil = zgodovina_vozil[-1]
    koncne_hitrosti_kmh = zgodovina_hitrosti[-1]

    koncni_tokovi = prometni_tok(
        koncno_stevilo_vozil,
        koncne_hitrosti_kmh,
    )

    print("\nKONČNO STANJE PO PETIH MINUTAH")
    print("-" * 54)

    print(
        f"{'Odsek':>6}"
        f"{'n_i':>14}"
        f"{'v_i':>16}"
        f"{'Phi_i':>16}"
    )

    print("-" * 54)

    for indeks in range(len(koncno_stevilo_vozil)):
        print(
            f"{indeks + 1:>6}"
            f"{koncno_stevilo_vozil>14.3f}"
            f"{koncne_hitrosti_kmh>16.3f}"
            f"{koncni_tokovi>16.3f}"
        )

    print("-" * 54)
    print("Enote: hitrosti [km/h], tokovi [vozil/h]")


def narisi_rezultate(
    casi_s: np.ndarray,
    zgodovina_vozil: np.ndarray,
    zgodovina_hitrosti: np.ndarray,
) -> None:
    """Nariše in shrani rezultate simulacije."""
    mapa_slik = Path("slike")
    mapa_slik.mkdir(exist_ok=True)

    casi_min = casi_s / 60.0

    slika, osi = plt.subplots(
        2,
        1,
        figsize=(10, 8),
        sharex=True,
    )

    stevilo_odsekov = zgodovina_vozil.shape[1]

    for indeks in range(stevilo_odsekov):
        oznaka = f"Odsek {indeks + 1}"

        osi[0].plot(
            casi_min,
            zgodovina_vozil[:, indeks],
            label=oznaka,
        )

        osi[1].plot(
            casi_min,
            zgodovina_hitrosti[:, indeks],
            label=oznaka,
        )

    osi[0].set_title("Število vozil po odsekih")
    osi[0].set_ylabel("Število vozil")
    osi[0].grid()
    osi[0].legend()

    osi[1].set_title("Povprečne hitrosti po odsekih")
    osi[1].set_xlabel("Čas [min]")
    osi[1].set_ylabel("Hitrost [km/h]")
    osi[1].grid()
    osi[1].legend()

    slika.tight_layout()

    pot_slike = mapa_slik / "osnovna_simulacija.png"

    slika.savefig(
        pot_slike,
        dpi=200,
    )

    print(f"\nGraf je shranjen v: {pot_slike}")

    plt.show()


def main() -> None:
    """Zažene osnovno simulacijo prometnega modela."""
    izpisi_zacetno_stanje()

    casi_s, zgodovina_vozil, zgodovina_hitrosti = simuliraj()

    izpisi_koncno_stanje(
        zgodovina_vozil,
        zgodovina_hitrosti,
    )

    narisi_rezultate(
        casi_s,
        zgodovina_vozil,
        zgodovina_hitrosti,
    )


if __name__ == "__main__":
    main()

