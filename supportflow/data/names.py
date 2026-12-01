"""Synthetic Brazilian names, emails and phone numbers for customers.

Olist is anonymized (no names or contact details), so every customer, including the real
Olist ones, gets a generated identity. Emails use the reserved example.com domain.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd

FIRST_NAMES = [
    "Ana", "Maria", "Mariana", "Juliana", "Fernanda", "Camila", "Beatriz", "Larissa", "Gabriela",
    "Amanda", "Leticia", "Bruna", "Patricia", "Carolina", "Aline", "Vanessa", "Renata", "Natalia",
    "Isabela", "Julia", "Luana", "Rafaela", "Priscila", "Tatiane", "Adriana", "Sabrina", "Helena",
    "Alice", "Manuela", "Valentina", "Livia", "Clara", "Sofia", "Cecilia", "Daniela", "Simone",
    "Lucas", "Gabriel", "Rafael", "Bruno", "Thiago", "Pedro", "Matheus", "Felipe", "Gustavo",
    "Rodrigo", "Diego", "Leonardo", "Marcelo", "Andre", "Eduardo", "Vinicius", "Ricardo", "Paulo",
    "Joao", "Carlos", "Fernando", "Daniel", "Henrique", "Caio", "Igor", "Murilo", "Renato",
    "Fabio", "Arthur", "Bernardo", "Davi", "Heitor", "Samuel", "Enzo", "Otavio", "Vitor",
]
SURNAMES = [
    "Silva", "Santos", "Oliveira", "Souza", "Rodrigues", "Ferreira", "Alves", "Pereira", "Lima",
    "Gomes", "Costa", "Ribeiro", "Martins", "Carvalho", "Almeida", "Lopes", "Soares", "Fernandes",
    "Vieira", "Barbosa", "Rocha", "Dias", "Nascimento", "Andrade", "Moreira", "Nunes", "Marques",
    "Machado", "Mendes", "Freitas", "Cardoso", "Ramos", "Goncalves", "Santana", "Teixeira",
    "Araujo", "Pinto", "Monteiro", "Moura", "Cavalcanti", "Batista", "Campos", "Correia",
    "Duarte", "Rezende", "Farias", "Castro", "Azevedo",
]
# Main area code (DDD) per state.
AREA_CODES = {
    "AC": 68, "AL": 82, "AP": 96, "AM": 92, "BA": 71, "CE": 85, "DF": 61, "ES": 27, "GO": 62,
    "MA": 98, "MT": 65, "MS": 67, "MG": 31, "PA": 91, "PB": 83, "PR": 41, "PE": 81, "PI": 86,
    "RJ": 21, "RN": 84, "RS": 51, "RO": 69, "RR": 95, "SC": 48, "SP": 11, "SE": 79, "TO": 63,
}


def slug(text: str) -> str:
    """'João Souza' -> 'joaosouza' (ASCII, lowercase, no spaces)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(ch for ch in ascii_text.lower() if ch.isalnum())


def make_people(rng: np.random.Generator, keys: np.ndarray, states: pd.Series,
                phone_share: float = 0.8) -> pd.DataFrame:
    """Names, unique emails (the key makes them unique) and optional phones for `keys`."""
    n = len(keys)
    first = pd.Series(rng.choice(FIRST_NAMES, n))
    last = pd.Series(rng.choice(SURNAMES, n))
    middle = pd.Series(rng.choice(SURNAMES, n))
    two_surnames = rng.random(n) < 0.35
    full_name = first + " " + last
    full_name = full_name.where(~two_surnames, first + " " + middle + " " + last)

    first_slug = first.map({name: slug(name) for name in FIRST_NAMES})
    last_slug = last.map({name: slug(name) for name in SURNAMES})
    email = first_slug + "." + last_slug + pd.Series(keys).astype(str) + "@example.com"

    area = states.reset_index(drop=True).map(AREA_CODES).fillna(11).astype(int).to_numpy()
    number = rng.integers(0, 10**8, n)
    phone = pd.Series([f"+55 {a} 9{x // 10_000:04d}-{x % 10_000:04d}" for a, x in zip(area, number)])
    phone = phone.where(rng.random(n) < phone_share)

    return pd.DataFrame({"key": keys, "full_name": full_name, "email": email, "phone": phone})
