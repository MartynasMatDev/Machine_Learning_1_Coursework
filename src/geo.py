"""
Geografiniai požymiai be interneto: vietovė → savivaldybė → koordinatės (GeoNames cities1000,
paketas `reverse_geocoder`). Urbanizacijos / rajonai priskiriami savivaldybei, kuriai priklauso;
nežinomi atvejai paliekami tušti (NaN). Koordinatės yra SAVIVALDYBĖS lygio.

Požymiai: geo_lat, geo_lon, atstumai (km) iki Marbeljos, Malagos centro, artimiausio pakrantės
taško, municipality (kategorija), is_subarea (urbanizacija, o ne pati savivaldybė).
"""
from __future__ import annotations
import os, unicodedata
import numpy as np
import pandas as pd

# urbanizacija / rajonas → savivaldybė (GeoNames pavadinimas)
SUBAREA = {
    # Marbella
    "Nueva Andalucía": "Marbella", "Puerto Banús": "Marbella", "San Pedro de Alcántara": "Marbella",
    "Elviria": "Marbella", "The Golden Mile": "Marbella", "Río Real": "Marbella", "Sierra Blanca": "Marbella",
    "Guadalmina Alta": "Marbella", "Guadalmina Baja": "Marbella", "El Rosario": "Marbella", "Cabopino": "Marbella",
    "Altos de los Monteros": "Marbella", "Reserva de Marbella": "Marbella", "Nagüeles": "Marbella",
    "Marbesa": "Marbella", "Hacienda Las Chapas": "Marbella", "Las Chapas": "Marbella", "Aloha": "Marbella",
    "Los Monteros": "Marbella", "Costabella": "Marbella", "Puerto de Cabopino": "Marbella", "Artola": "Marbella",
    "Las Brisas": "Marbella", "Bahía de Marbella": "Marbella", "Santa Clara": "Marbella", "La Campana": "Marbella",
    "Carib Playa": "Marbella", "Cortijo Blanco": "Marbella", "Torre Real": "Marbella", "La Mairena": "Marbella",
    # Estepona
    "New Golden Mile": "Estepona", "El Paraiso": "Estepona", "Atalaya": "Estepona", "Cancelada": "Estepona",
    "Selwo": "Estepona", "Costalita": "Estepona", "Bel Air": "Estepona", "Valle Romano": "Estepona",
    "Benamara": "Estepona", "Hacienda del Sol": "Estepona", "El Padron": "Estepona", "Diana Park": "Estepona",
    "El Presidente": "Estepona", "Benavista": "Estepona",
    # Benahavís
    "La Quinta": "Benahavis", "Los Arqueros": "Benahavis", "Los Flamingos": "Benahavis", "La Zagaleta": "Benahavis",
    "Monte Halcones": "Benahavis", "La Heredia": "Benahavis", "El Madroñal": "Benahavis",
    # Mijas
    "Calahonda": "Mijas", "Mijas Costa": "Mijas", "Riviera del Sol": "Mijas", "La Cala de Mijas": "Mijas",
    "Mijas Golf": "Mijas", "La Cala Golf": "Mijas", "Las Lagunas": "Mijas", "El Faro": "Mijas",
    "Cerros del Aguila": "Mijas", "Miraflores": "Mijas", "El Chaparral": "Mijas", "La Cala Hills": "Mijas",
    "La Cala": "Mijas", "Valtocado": "Mijas", "Sierrezuela": "Mijas", "Calanova Golf": "Mijas",
    "Torrenueva": "Mijas", "Campo Mijas": "Mijas", "El Coto": "Mijas", "Calypso": "Mijas",
    # Fuengirola
    "Los Boliches": "Fuengirola", "Torreblanca": "Fuengirola", "Los Pacos": "Fuengirola", "Carvajal": "Fuengirola",
    # Benalmádena
    "Benalmadena Costa": "Benalmadena", "Benalmadena Pueblo": "Benalmadena", "Torrequebrada": "Benalmadena",
    "Arroyo de la Miel": "Benalmadena", "Torremuelle": "Benalmadena", "La Capellania": "Benalmadena",
    # Torremolinos
    "Torremolinos Centro": "Torremolinos", "La Carihuela": "Torremolinos", "Playamar": "Torremolinos",
    "El Pinillo": "Torremolinos", "Los Alamos": "Torremolinos", "Montemar": "Torremolinos",
    "Bajondillo": "Torremolinos",
    # Manilva / Casares
    "La Duquesa": "Manilva", "San Luis de Sabinillas": "Manilva", "Punta Chullera": "Manilva",
    "Casares Playa": "Casares", "Casares Pueblo": "Casares", "Doña Julia": "Casares",
    # San Roque (Sotogrande)
    "Sotogrande": "San Roque", "Sotogrande Alto": "San Roque", "Sotogrande Costa": "San Roque",
    "Sotogrande Puerto": "San Roque", "Sotogrande Marina": "San Roque", "Sotogrande Playa": "San Roque",
    "San Roque Club": "San Roque", "La Alcaidesa": "San Roque", "Torreguadiaro": "San Roque",
    "Guadiaro": "San Roque", "Pueblo Nuevo de Guadiaro": "San Roque", "San Enrique": "San Roque",
    "San Diego": "San Roque", "La Línea": "La Linea de la Concepcion",
    # Málaga (miesto rajonai)
    "Málaga Centro": "Malaga", "Málaga Este": "Malaga", "Churriana": "Malaga", "Teatinos": "Malaga",
    "Campanillas": "Malaga", "Centro Histórico": "Malaga", "La Trinidad": "Malaga",
    "Pinares de San Antón": "Malaga", "Puerto de la Torre": "Malaga", "Pedregalejo": "Malaga",
    "Ciudad Jardín": "Malaga", "Paseo Marítimo Oeste": "Malaga", "Cerrado de Calderón": "Malaga",
    "El Candado": "Malaga", "Huelin": "Malaga", "Parque Tecnológico": "Malaga", "Bailen Miraflores": "Malaga",
    "Malagueta": "Malaga", "La Luz": "Malaga", "Nuevo San Andrés": "Malaga", "La Palmilla": "Malaga",
    "Conde de Ureña": "Malaga", "Guadalmar": "Malaga", "Puerta Blanca": "Malaga", "La Goleta": "Malaga",
    "Las Delicias": "Malaga", "Capuchinos": "Malaga", "Soho": "Malaga", "Parque Clavero": "Malaga",
    "Olletas": "Malaga", "El Atabal": "Malaga", "Montes de Málaga": "Malaga", "Martiricos": "Malaga",
    "El Palo": "Malaga", "Cruz del Humilladero": "Malaga", "La Victoria": "Malaga",
    # vidaus vietovės
    "Alhaurin Golf": "Alhaurin el Grande", "Lauro Golf": "Alhaurin de la Torre",
    "Villafranco del Guadalhorce": "Alhaurin el Grande", "Gibralgalia": "Cartama", "Zalea": "Pizarra",
    "El Chorro": "Alora", "Villanueva De La Concepcion": "Antequera", "El Torcal": "Antequera",
    "Estación de Gaucin": "Cortes de la Frontera",
}

COAST_TOWNS = ["Algeciras", "San Roque", "Manilva", "Estepona", "Marbella", "Fuengirola", "Benalmadena",
               "Torremolinos", "Malaga", "Rincon de la Victoria", "Velez-Malaga", "Nerja"]


def _norm(s) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()


def _gazetteer() -> dict:
    import reverse_geocoder
    g = pd.read_csv(os.path.join(os.path.dirname(reverse_geocoder.__file__), "rg_cities1000.csv"))
    g = g[(g["cc"] == "ES") & g["admin2"].astype(str).str.contains("Malaga|Cadiz|Granada")]
    return {_norm(r["name"]): (float(r["lat"]), float(r["lon"]), r["name"]) for _, r in g.iterrows()}


def _hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def geo_features(loc: pd.Series) -> pd.DataFrame:
    gz = _gazetteer()
    rows = []
    for name in loc:
        n = _norm(name)
        if n in gz:
            muni, sub = gz[n], 0
        elif name in SUBAREA and _norm(SUBAREA[name]) in gz:
            muni, sub = gz[_norm(SUBAREA[name])], 1
        else:
            muni, sub = (np.nan, np.nan, "unknown"), np.nan
        rows.append((muni[0], muni[1], muni[2], sub))
    df = pd.DataFrame(rows, columns=["geo_lat", "geo_lon", "municipality", "is_subarea"], index=loc.index)
    mar, mal = gz["marbella"], gz["malaga"]
    df["dist_marbella"] = _hav(df["geo_lat"], df["geo_lon"], mar[0], mar[1])
    df["dist_malaga"] = _hav(df["geo_lat"], df["geo_lon"], mal[0], mal[1])
    coast = np.array([gz[_norm(t)][:2] for t in COAST_TOWNS if _norm(t) in gz])
    d = np.stack([_hav(df["geo_lat"].values, df["geo_lon"].values, la, lo) for la, lo in coast], 1)
    df["dist_coast"] = np.nanmin(np.where(np.isnan(d), np.inf, d), 1)
    df.loc[df["geo_lat"].isna(), "dist_coast"] = np.nan
    return df
