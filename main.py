import pandas as pd
import glob
import os
import pickle
import hashlib
import inspect
import numpy as np
import re
import sys
from datetime import datetime
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss
from sklearn.model_selection import TimeSeriesSplit

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_VERFUEGBAR = True
except ImportError:
    OPTUNA_VERFUEGBAR = False

try:
    import lightgbm as lgb
    LGB_VERFUEGBAR = True
except ImportError:
    LGB_VERFUEGBAR = False

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ════════════════════════════════════════════════════════════
#  KONSTANTEN
# ════════════════════════════════════════════════════════════

HALBWERTSZEIT_TAGE  = 210.0
ZERFALLS_KONSTANTE  = np.log(2) / HALBWERTSZEIT_TAGE

FORM_HALBWERTSZEIT  = 60.0
FORM_ZERFALL        = np.log(2) / FORM_HALBWERTSZEIT

# NEU v19: Kurzfristige Form (letzte 2-3 Wochen)
HOTSTREAK_HWZ       = 21.0
HOTSTREAK_ZERFALL   = np.log(2) / HOTSTREAK_HWZ

RANDOM_SEED         = 42

QUALITAETS_SKALAR   = {"G": 5, "F": 5, "M": 4, "O": 4,
                        "A": 3, "500": 3, "250": 2, "C": 1, "D": 1}
BEKANNTE_BELAGE     = {"Hard", "Clay", "Grass", "Carpet", "Unknown"}

ELO_K_MIN           = 16
ELO_K_MAX           = 48
ELO_K_REIFE_GRENZE  = 80

ALTER_PEAK          = 26.5
ALTER_KURVEN_SKALAR = 60.0

CODE_VERSION        = "v19"

CACHE_DATEI         = f"modell_daten_cache_{CODE_VERSION}.pkl"
ZUSTAND_DATEI       = f"spielerzustand_{CODE_VERSION}.pkl"
MODELL_DATEI        = "modell.pkl"
DATEN_ORDNER        = "data"


# ════════════════════════════════════════════════════════════
#  ENSEMBLE-MODELL KLASSE
# ════════════════════════════════════════════════════════════

class EnsembleModell:
    def __init__(self, modelle: list, gewichte: list = None):
        self.modelle = modelle
        self.gewichte = gewichte if gewichte else [1.0 / len(modelle)] * len(modelle)

    def predict_proba(self, X):
        import numpy as np
        probs = np.zeros((len(X), 2))
        for m, w in zip(self.modelle, self.gewichte):
            probs += w * m.predict_proba(X)
        return probs

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def calibrated_classifiers_(self):
        return getattr(self.modelle[0], "calibrated_classifiers_", [])


# ════════════════════════════════════════════════════════════
#  HILFSFUNKTIONEN
# ════════════════════════════════════════════════════════════

def normalisiere_indoor(wert):
    if pd.isna(wert):
        return 0
    s = str(wert).strip().upper()
    if s in ("I", "1", "1.0", "TRUE", "INDOOR"):
        return 1
    return 0


def normalisiere_text(wert, default=""):
    if pd.isna(wert):
        return default
    text = str(wert).strip()
    if not text or text.lower() in {"nan", "none"}:
        return default
    return text


def normalisiere_belag(wert):
    text = normalisiere_text(wert, "Unknown").lower()
    mapping = {
        "hard":    "Hard",
        "clay":    "Clay",
        "grass":   "Grass",
        "carpet":  "Carpet",
        "unknown": "Unknown",
    }
    return mapping.get(text, "Unknown")


def normalisiere_level(wert):
    return normalisiere_text(wert, "Unknown").upper()


def normalisiere_hand(wert):
    hand = normalisiere_text(wert, "U").upper()
    return hand if hand in {"L", "R", "U"} else "U"


def normalisiere_entry(wert):
    return normalisiere_text(wert, "DIR").upper()


def zahl_oder_default(wert, default):
    try:
        if pd.isna(wert):
            return default
        return float(wert)
    except (TypeError, ValueError):
        return default


def normalisiere_spieler_id(wert):
    if pd.isna(wert):
        return ""
    if isinstance(wert, (int, np.integer)):
        return str(int(wert))
    if isinstance(wert, (float, np.floating)) and np.isfinite(wert) and wert.is_integer():
        return str(int(wert))
    spieler_id = str(wert).strip()
    if not spieler_id or spieler_id.lower() in {"nan", "none"}:
        return ""
    if re.fullmatch(r"\d+\.0", spieler_id):
        return spieler_id[:-2]
    return spieler_id


def ist_ret_match(score_str) -> bool:
    if pd.isna(score_str):
        return False
    return any(x in str(score_str).upper() for x in ("RET", "W/O", "DEF", "ABD"))


def extrahiere_score_features(score_str, best_of):
    if pd.isna(score_str):
        return 0, 0, 0, 0, 0

    w_games = l_games = w_tbs = l_tbs = 0
    valid_sets = []

    for s in str(score_str).split():
        if any(x in s for x in ("RET", "W/O", "DEF", "ABD")):
            continue
        s_clean = re.sub(r"\(\d+\)", "", s)
        parts   = s_clean.split("-")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            wg, lg = int(parts[0]), int(parts[1])
            w_games += wg
            l_games += lg
            if wg == 7 and lg == 6:
                w_tbs += 1
            elif wg == 6 and lg == 7:
                l_tbs += 1
            valid_sets.append(s_clean)

    num_sets    = len(valid_sets)
    max_sets    = int(best_of) if not pd.isna(best_of) else 3
    is_deciding = int(num_sets == max_sets)

    return w_games, l_games, w_tbs, l_tbs, is_deciding


def berechne_elo_wahrscheinlichkeit(elo_a, elo_b):
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def dynamischer_k_faktor(n_matches: int) -> float:
    fortschritt = min(n_matches / ELO_K_REIFE_GRENZE, 1.0)
    return ELO_K_MAX - (ELO_K_MAX - ELO_K_MIN) * fortschritt


def update_elo(elo_winner, elo_loser, n_winner=50, n_loser=50):
    prob     = berechne_elo_wahrscheinlichkeit(elo_winner, elo_loser)
    k_winner = dynamischer_k_faktor(n_winner)
    k_loser  = dynamischer_k_faktor(n_loser)
    return (
        elo_winner + k_winner * (1.0 - prob),
        elo_loser  + k_loser  * (0.0 - (1.0 - prob)),
    )


def matches_vor_datum(historie, aktuelles_datum):
    return [m for m in historie if (aktuelles_datum - m["datum"]).days > 0]


def matches_im_zeitfenster(historie, aktuelles_datum, tage_fenster):
    return [
        m for m in historie
        if 0 < (aktuelles_datum - m["datum"]).days <= tage_fenster
    ]


def setze_dummy_spalten(df, feature_spalten, prefix, wert):
    ziel = f"{prefix}{wert}"
    for col in feature_spalten:
        if col.startswith(prefix):
            df[col] = int(col == ziel)


def berechne_code_hash() -> str:
    quellcode = inspect.getsource(sys.modules[__name__])
    return hashlib.sha256(quellcode.encode()).hexdigest()[:16]


# ════════════════════════════════════════════════════════════
#  FEATURE-FUNKTIONEN
# ════════════════════════════════════════════════════════════

def berechne_recent_form(historie, datum) -> float:
    """Exponentiell gewichtete Siegquote (FORM_HALBWERTSZEIT)."""
    rel = matches_vor_datum(historie, datum) if isinstance(historie, list) and \
          (not historie or "datum" not in (historie[0] if isinstance(historie[0], dict) else {})) \
          else historie
    # Sicherstellen, dass wir wirklich nur Matches vor datum nutzen
    if not isinstance(rel, list):
        rel = []
    rel = [m for m in rel if isinstance(m, dict) and "datum" in m
           and (datum - m["datum"]).days > 0]

    if not rel:
        return 0.5

    gsum = ssum = 0.0
    for m in rel:
        t = max((datum - m["datum"]).days, 0)
        g = np.exp(-FORM_ZERFALL * t)
        gsum += g
        if m["is_winner"]:
            ssum += g

    return ssum / gsum if gsum > 0 else 0.5


def berechne_hot_streak_form(historie, datum) -> float:
    """
    NEU v19: Sehr kurzfristige Form (letzte ~3 Wochen).
    Ergänzt recent_form für den 'heißen Spieler'-Effekt.
    """
    rel = [m for m in historie if isinstance(m, dict) and "datum" in m
           and 0 < (datum - m["datum"]).days <= 21]
    if not rel:
        return 0.5

    gsum = ssum = 0.0
    for m in rel:
        t = max((datum - m["datum"]).days, 0)
        g = np.exp(-HOTSTREAK_ZERFALL * t)
        gsum += g
        if m["is_winner"]:
            ssum += g

    return ssum / gsum if gsum > 0 else 0.5


def berechne_streak(historie, datum) -> int:
    """Aktuelle Sieges- oder Niederlagenserie (positiv=Siege, negativ=Niederlagen)."""
    rel = sorted(
        [m for m in historie if (datum - m["datum"]).days > 0],
        key=lambda x: x["datum"]
    )
    if not rel:
        return 0

    letzter_status = rel[-1]["is_winner"]
    streak = 0.0

    for m in reversed(rel):
        if m["is_winner"] == letzter_status:
            streak += 0.5 if m.get("is_ret", False) else 1.0
        else:
            break

    return int(streak) if letzter_status else -int(streak)


def berechne_ranking_momentum(info_hist: list, datum, tage: int = 90) -> float:
    """Veränderung der Rankingpunkte in letzten N Tagen."""
    if not info_hist:
        return 0.0

    datum = pd.Timestamp(datum)
    rel   = [i for i in info_hist if 0 < (datum - i["datum"]).days <= tage]

    if len(rel) < 2:
        return 0.0

    rel_sort = sorted(rel, key=lambda x: x["datum"])
    return float(rel_sort[-1]["rank_points"] - rel_sort[0]["rank_points"])


def berechne_surface_transition(historie, datum, aktueller_belag) -> int:
    """Tage seit letztem Match auf diesem Belag (0 = kein Wechsel)."""
    rel = [m for m in historie if (datum - m["datum"]).days > 0]
    if not rel:
        return 180

    auf_belag = [m for m in rel if m["belag"] == aktueller_belag]
    if not auf_belag:
        return 365

    letztes_gesamt    = rel[-1]["datum"]
    letztes_auf_belag = max(m["datum"] for m in auf_belag)

    tage_seit_belag  = (datum - letztes_auf_belag).days
    tage_seit_gesamt = (datum - letztes_gesamt).days

    return 0 if tage_seit_belag == tage_seit_gesamt else tage_seit_belag


def berechne_age_curve(alter: float) -> float:
    """Quadratische Alterskurve: Peak bei ALTER_PEAK."""
    return -((alter - ALTER_PEAK) ** 2) / ALTER_KURVEN_SKALAR


def berechne_sdi(first_pct: float, first_won: float, second_won: float) -> float:
    """Serve Dominance Index: Gesamteffizienz des Aufschlagspiels [0,1]."""
    if first_pct <= 0:
        return 0.0
    return first_pct * first_won + (1.0 - first_pct) * second_won


# NEU v19: Serve/Return-Balance
def berechne_serve_return_balance(b_ass, b_df, b_bp, b_ret) -> float:
    """
    Kombinierter Aufschlag-Rückschlag-Index.
    Hoher Aufschlag (ass, bp_save) - geringe Doppelfehler + guter Return.
    Returns: z-score-artiger Wert, typisch [-1, +1]
    """
    aufschlag = b_ass - b_df + b_bp
    rueckschlag = b_ret
    return (aufschlag + rueckschlag) / 2.0


# NEU v19: Belag-spezifische Siegquote
def berechne_surface_winrate(historie, datum, belag, tage=730) -> float:
    """Siegquote auf einem bestimmten Belag in den letzten N Tagen."""
    rel = [
        m for m in historie
        if m["belag"] == belag
        and 0 < (datum - m["datum"]).days <= tage
        and not m.get("is_ret", False)
    ]
    if not rel:
        return 0.5
    return sum(1 for m in rel if m["is_winner"]) / len(rel)


# NEU v19: Anpassungsfähigkeit (wie gut spielt jemand auf NICHT-Heimbelag)
def berechne_adaptabilitaet(historie, datum, aktueller_belag, tage=365) -> float:
    """
    Differenz zwischen Gesamt-Siegquote und Belag-Siegquote.
    Positiv = auf diesem Belag besser als im Schnitt (Spezialist).
    Negativ = auf diesem Belag schlechter (muss sich anpassen).
    """
    alle_matches = [
        m for m in historie
        if 0 < (datum - m["datum"]).days <= tage
        and not m.get("is_ret", False)
    ]
    belag_matches = [m for m in alle_matches if m["belag"] == aktueller_belag]

    if not alle_matches or not belag_matches:
        return 0.0

    gesamt_wr = sum(1 for m in alle_matches  if m["is_winner"]) / len(alle_matches)
    belag_wr  = sum(1 for m in belag_matches if m["is_winner"]) / len(belag_matches)
    return belag_wr - gesamt_wr


def berechne_konfidenz_level(prob: float) -> tuple:
    abstand = abs(prob - 0.5) * 2
    if abstand >= 0.40:
        return "SEHR HOCH", "★★★★★"
    elif abstand >= 0.28:
        return "HOCH",      "★★★★☆"
    elif abstand >= 0.18:
        return "MITTEL",    "★★★☆☆"
    elif abstand >= 0.10:
        return "NIEDRIG",   "★★☆☆☆"
    else:
        return "SEHR NIEDRIG", "★☆☆☆☆"


# ════════════════════════════════════════════════════════════
#  STATISTIKEN
# ════════════════════════════════════════════════════════════

def berechne_spieler_stats(historie, aktuelles_datum, tage_fenster):
    """Basis-Statistiken. Retirement-Matches werden ausgeschlossen."""
    relevante    = matches_im_zeitfenster(historie, aktuelles_datum, tage_fenster)
    vollstaendig = [m for m in relevante if not m.get("is_ret", False)]

    if not vollstaendig:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0

    def s(key, src=vollstaendig):
        return sum(m[key] for m in src)

    sum_svpt     = s("svpt")
    sum_1st_in   = s("first_in")
    sum_2nd_svpt = max(sum_svpt - sum_1st_in, 0)
    sum_bp_faced = s("bp_faced")
    sum_ret_pl   = s("ret_pts_played")
    sum_bp_opps  = s("bp_opportunities")
    sum_dec_pl   = sum(1 for m in vollstaendig if m["is_deciding"])

    ass_q   = s("aces")        / sum_svpt     if sum_svpt     > 0 else 0.0
    df_q    = s("dfs")         / sum_svpt     if sum_svpt     > 0 else 0.0
    bp_save = s("bp_saved")    / sum_bp_faced if sum_bp_faced > 0 else 0.0
    ret_win = s("ret_pts_won") / sum_ret_pl   if sum_ret_pl   > 0 else 0.0
    bp_conv = s("bp_converted")/ sum_bp_opps  if sum_bp_opps  > 0 else 0.0

    dec_q = (
        sum(m["deciding_won"] for m in vollstaendig if m["is_deciding"]) / sum_dec_pl
        if sum_dec_pl > 0 else 0.5
    )

    first_serve_pct = sum_1st_in      / sum_svpt     if sum_svpt     > 0 else 0.0
    first_won_pct   = s("first_won")  / sum_1st_in   if sum_1st_in   > 0 else 0.0
    second_won_pct  = s("second_won") / sum_2nd_svpt if sum_2nd_svpt > 0 else 0.0

    return (
        ass_q, df_q, bp_save, ret_win, bp_conv, dec_q,
        s("minutes"), first_serve_pct, first_won_pct, second_won_pct
    )


def berechne_ermuedung(historie, aktuelles_datum, tage_fenster=7):
    """Ermüdungs-Metrik: Minutes + Match-Anzahl, exponentiell gewichtet."""
    rel = matches_im_zeitfenster(historie, aktuelles_datum, tage_fenster)
    if not rel:
        return 0.0, 0

    # NEU v19: Auch die Ermüdung exponentiell abklingen lassen
    gsum_min   = 0.0
    match_cnt  = 0.0
    datum      = aktuelles_datum

    for m in rel:
        t = max((datum - m["datum"]).days, 0)
        g = np.exp(-np.log(2) / 3.0 * t)   # Halbwertszeit 3 Tage
        gsum_min  += m["minutes"] * g
        match_cnt += (0.5 if m.get("is_ret", False) else 1.0) * g

    return gsum_min, match_cnt


def berechne_tb_stats(historie, aktuelles_datum, aktueller_belag, tage_fenster=730):
    rel = [
        m for m in matches_im_zeitfenster(historie, aktuelles_datum, tage_fenster)
        if not m.get("is_ret", False)
    ]
    if not rel:
        return 0.5, 0.5

    tb_won_all  = sum(m["tb_won"]    for m in rel)
    tb_play_all = sum(m["tb_played"] for m in rel)
    surf        = [m for m in rel if m["belag"] == aktueller_belag]
    tb_won_s    = sum(m["tb_won"]    for m in surf)
    tb_play_s   = sum(m["tb_played"] for m in surf)

    return (
        tb_won_all / tb_play_all if tb_play_all > 0 else 0.5,
        tb_won_s   / tb_play_s   if tb_play_s   > 0 else 0.5,
    )


def berechne_game_dominanz(historie, aktuelles_datum, aktueller_belag, tage_fenster=365):
    rel = [
        m for m in matches_im_zeitfenster(historie, aktuelles_datum, tage_fenster)
        if not m.get("is_ret", False)
    ]
    if not rel:
        return 0.0, 0.0

    dom_all  = sum(m["games_won"] - m["games_lost"] for m in rel) / len(rel)
    surf     = [m for m in rel if m["belag"] == aktueller_belag]
    dom_surf = (
        sum(m["games_won"] - m["games_lost"] for m in surf) / len(surf)
        if surf else 0.0
    )
    return dom_all, dom_surf


# ════════════════════════════════════════════════════════════
#  DATEN LADEN
# ════════════════════════════════════════════════════════════

def lade_lokale_daten(ordner_pfad):
    print(f"Suche nach CSV-Dateien in '{ordner_pfad}'...")
    alle_dateien = sorted(glob.glob(os.path.join(ordner_pfad, "*.csv")))
    tabellen = []

    for datei in alle_dateien:
        try:
            df = pd.read_csv(datei, encoding="ISO-8859-1", low_memory=False)
            df.columns = df.columns.str.strip()
            tabellen.append(df)
            print(f"  ✓ {os.path.basename(datei)} ({len(df)} Matches)")
        except Exception as e:
            print(f"  ✗ Fehler bei {datei}: {e}")

    if tabellen:
        gesamt = pd.concat(tabellen, ignore_index=True)
        print(f"Gesamt: {len(gesamt)} Matches geladen.")
        return gesamt

    print("Keine Daten gefunden.")
    return None


# ════════════════════════════════════════════════════════════
#  FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════

def strukturiere_daten_fuer_modell(df):
    print("\nStrukturiere Daten für Modell...")

    pflicht_spalten = [
        "tourney_date", "match_num", "winner_id", "loser_id", "score",
        "winner_rank_points", "loser_rank_points",
        "winner_age", "loser_age", "winner_ht", "loser_ht",
        "surface", "tourney_level", "winner_hand", "loser_hand",
        "indoor", "winner_entry", "loser_entry",
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
        "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
        "l_bpSaved", "l_bpFaced",
        "minutes",
    ]

    optionale_spalten = {
        "best_of":     3,
        "winner_rank": 500,
        "loser_rank":  500,
        "winner_name": "",
        "loser_name":  "",
    }

    fehlend = [s for s in pflicht_spalten if s not in df.columns]
    if fehlend:
        print(f"FEHLER: Folgende Spalten fehlen: {fehlend}")
        return None, None, None, None, None, None, None

    alle_spalten = pflicht_spalten + [c for c in optionale_spalten if c in df.columns]
    df_clean     = df[alle_spalten].copy()

    for col, default in optionale_spalten.items():
        if col not in df_clean.columns:
            df_clean[col] = default

    df_clean["winner_id"] = df_clean["winner_id"].apply(normalisiere_spieler_id)
    df_clean["loser_id"]  = df_clean["loser_id"].apply(normalisiere_spieler_id)
    df_clean = df_clean[(df_clean["winner_id"] != "") & (df_clean["loser_id"] != "")]

    df_clean["tourney_date"] = pd.to_datetime(
        df_clean["tourney_date"], format="%Y%m%d", errors="coerce"
    )
    df_clean = df_clean.dropna(subset=["tourney_date"])
    df_clean = df_clean.sort_values(["tourney_date", "match_num"]).reset_index(drop=True)

    df_clean["is_ret"]    = df_clean["score"].apply(ist_ret_match)
    ret_anteil            = df_clean["is_ret"].mean() * 100
    print(f"  → Retirement-Matches: {df_clean['is_ret'].sum()} ({ret_anteil:.1f}%)")

    df_clean["surface"]       = df_clean["surface"].apply(normalisiere_belag)
    df_clean["tourney_level"] = df_clean["tourney_level"].apply(normalisiere_level)
    df_clean["winner_hand"]   = df_clean["winner_hand"].apply(normalisiere_hand)
    df_clean["loser_hand"]    = df_clean["loser_hand"].apply(normalisiere_hand)
    df_clean["winner_entry"]  = df_clean["winner_entry"].apply(normalisiere_entry)
    df_clean["loser_entry"]   = df_clean["loser_entry"].apply(normalisiere_entry)
    df_clean["winner_name"]   = df_clean["winner_name"].apply(normalisiere_text)
    df_clean["loser_name"]    = df_clean["loser_name"].apply(normalisiere_text)
    df_clean["indoor"]        = df_clean["indoor"].apply(normalisiere_indoor)

    stat_cols = [
        "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
        "w_bpSaved", "w_bpFaced",
        "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
        "l_bpSaved", "l_bpFaced", "minutes",
    ]
    for c in stat_cols:
        df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce").fillna(0)

    df_clean["best_of"]     = pd.to_numeric(df_clean["best_of"],     errors="coerce").fillna(3)
    df_clean["winner_rank"] = pd.to_numeric(df_clean["winner_rank"], errors="coerce")
    df_clean["loser_rank"]  = pd.to_numeric(df_clean["loser_rank"],  errors="coerce")

    num_cols = [
        "winner_rank_points", "loser_rank_points",
        "winner_age", "loser_age", "winner_ht", "loser_ht",
    ]
    for c in num_cols:
        df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")

    df_clean = df_clean.dropna(subset=num_cols).reset_index(drop=True)

    for col in ("winner_rank", "loser_rank"):
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    h2h_historie          = {}
    spieler_historie      = {}
    spieler_namen         = {}
    spieler_info_historie = {}
    spieler_elo_global    = {}
    spieler_elo_surface   = {b: {} for b in BEKANNTE_BELAGE}
    spieler_elo_matches         = {}
    spieler_elo_surface_matches = {b: {} for b in BEKANNTE_BELAGE}

    cols = [
        "h2h_g", "h2h_b", "h2h_gd",
        "w_b_ass", "w_b_df", "w_b_bp", "w_b_ret", "w_b_bpc", "w_b_dec",
        "w_b_1st_pct", "w_b_1st_won", "w_b_2nd_won",
        "w_trend", "w_erm_min", "w_erm_cnt", "w_ina", "w_elo_g", "w_elo_s",
        "w_lvl", "w_ind", "w_squ", "w_tb_a", "w_tb_s", "w_da", "w_ds",
        "w_form", "w_streak", "w_rank_mom", "w_surf_trans", "w_age_curve", "w_sdi",
        # NEU v19
        "w_hot_form", "w_surf_wr", "w_adaptabilitaet", "w_srb",

        "l_b_ass", "l_b_df", "l_b_bp", "l_b_ret", "l_b_bpc", "l_b_dec",
        "l_b_1st_pct", "l_b_1st_won", "l_b_2nd_won",
        "l_trend", "l_erm_min", "l_erm_cnt", "l_ina", "l_elo_g", "l_elo_s",
        "l_lvl", "l_ind", "l_squ", "l_tb_a", "l_tb_s", "l_da", "l_ds",
        "l_form", "l_streak", "l_rank_mom", "l_surf_trans", "l_age_curve", "l_sdi",
        # NEU v19
        "l_hot_form", "l_surf_wr", "l_adaptabilitaet", "l_srb",
    ]

    buf   = {c: [] for c in cols}
    total = len(df_clean)
    print(f"Verarbeite {total} Matches...")

    for idx, row in df_clean.iterrows():
        if idx % 5000 == 0:
            print(f"  {idx}/{total}", end="\r")

        datum  = row["tourney_date"]
        w_id   = normalisiere_spieler_id(row["winner_id"])
        l_id   = normalisiere_spieler_id(row["loser_id"])
        w_name = normalisiere_text(row["winner_name"], w_id)
        l_name = normalisiere_text(row["loser_name"], l_id)
        is_ret = bool(row["is_ret"])

        spieler_namen.setdefault(w_id, w_name)
        spieler_namen.setdefault(l_id, l_name)
        spieler_info_historie.setdefault(w_id, [])
        spieler_info_historie.setdefault(l_id, [])

        for pid, name, prefix in [(w_id, w_name, "winner"), (l_id, l_name, "loser")]:
            spieler_info_historie[pid].append({
                "datum":       datum,
                "name":        name,
                "hand":        row[f"{prefix}_hand"],
                "age":         float(row[f"{prefix}_age"]),
                "ht":          float(row[f"{prefix}_ht"]),
                "rank":        float(row[f"{prefix}_rank"]),
                "rank_points": float(row[f"{prefix}_rank_points"]),
            })

        belag   = row["surface"] if row["surface"] in BEKANNTE_BELAGE else "Unknown"
        level   = str(row["tourney_level"]).upper()
        indoor  = row["indoor"]
        best_of = row["best_of"]

        w_eg = spieler_elo_global.get(w_id, 1500.0)
        l_eg = spieler_elo_global.get(l_id, 1500.0)
        w_es = spieler_elo_surface[belag].get(w_id, 1500.0)
        l_es = spieler_elo_surface[belag].get(l_id, 1500.0)
        w_n_g = spieler_elo_matches.get(w_id, 0)
        l_n_g = spieler_elo_matches.get(l_id, 0)
        w_n_s = spieler_elo_surface_matches[belag].get(w_id, 0)
        l_n_s = spieler_elo_surface_matches[belag].get(l_id, 0)

        buf["w_elo_g"].append(w_eg)
        buf["l_elo_g"].append(l_eg)
        buf["w_elo_s"].append(w_es)
        buf["l_elo_s"].append(l_es)

        paar = tuple(sorted([w_id, l_id]))
        h2h_historie.setdefault(paar, [])

        h2h_g = h2h_b = h2h_gd = 0.0
        for d in h2h_historie[paar]:
            t = max((datum - d["datum"]).days, 0)
            g = np.exp(-ZERFALLS_KONSTANTE * t)
            s = 1 if d["sieger"] == w_id else -1
            h2h_g  += s * g
            h2h_gd += s * (d["games_w"] - d["games_l"])
            if d["belag"] == belag:
                h2h_b += s * g

        n = len(h2h_historie[paar])
        buf["h2h_g"].append(h2h_g)
        buf["h2h_b"].append(h2h_b)
        buf["h2h_gd"].append(h2h_gd / n if n > 0 else 0.0)

        for pid, pre, alter in [
            (w_id, "w", float(row["winner_age"])),
            (l_id, "l", float(row["loser_age"])),
        ]:
            spieler_historie.setdefault(pid, [])
            hist = spieler_historie[pid]

            (b_ass, b_df, b_bp, b_ret, b_bpc, b_dec, _,
             b_1st_pct, b_1st_won, b_2nd_won) = berechne_spieler_stats(hist, datum, 730)

            (m_ass, m_df, m_bp, m_ret, m_bpc, _, _,
             m_1st_pct, m_1st_won, m_2nd_won) = berechne_spieler_stats(hist, datum, 28)

            erm_min, erm_cnt = berechne_ermuedung(hist, datum, 7)
            tb_a, tb_s       = berechne_tb_stats(hist, datum, belag, 730)
            da, ds           = berechne_game_dominanz(hist, datum, belag, 365)

            ina   = (datum - hist[-1]["datum"]).days if hist else 90
            trend = (
                (m_ass - b_ass) - (m_df - b_df) +
                (m_bp  - b_bp)  + (m_ret - b_ret) + (m_bpc - b_bpc)
            )
            lvl_erf = sum(1 for m in hist if m["level"] == level)

            in_m  = [m for m in hist if m["indoor"] == 1]
            out_m = [m for m in hist if m["indoor"] == 0]
            in_w  = sum(1 for m in in_m  if m["is_winner"]) / len(in_m)  if in_m  else 0.0
            out_w = sum(1 for m in out_m if m["is_winner"]) / len(out_m) if out_m else 0.0

            squ = sum(
                QUALITAETS_SKALAR.get(m["level"], 1)
                for m in hist
                if m["is_winner"] and (datum - m["datum"]).days <= 365
            )

            form       = berechne_recent_form(hist, datum)
            streak     = berechne_streak(hist, datum)
            rank_mom   = berechne_ranking_momentum(spieler_info_historie.get(pid, []), datum, 90)
            surf_trans = berechne_surface_transition(hist, datum, belag)
            age_curve  = berechne_age_curve(alter)
            sdi        = berechne_sdi(b_1st_pct, b_1st_won, b_2nd_won)

            # NEU v19
            hot_form      = berechne_hot_streak_form(hist, datum)
            surf_wr       = berechne_surface_winrate(hist, datum, belag, 730)
            adaptabilitaet= berechne_adaptabilitaet(hist, datum, belag, 365)
            srb           = berechne_serve_return_balance(b_ass, b_df, b_bp, b_ret)

            values = [
                ("b_ass",        b_ass),     ("b_df",       b_df),
                ("b_bp",         b_bp),      ("b_ret",      b_ret),
                ("b_bpc",        b_bpc),     ("b_dec",      b_dec),
                ("b_1st_pct",    b_1st_pct), ("b_1st_won",  b_1st_won),
                ("b_2nd_won",    b_2nd_won),
                ("trend",        trend),
                ("erm_min",      erm_min),   ("erm_cnt",    erm_cnt),
                ("ina",          ina),
                ("lvl",          lvl_erf),
                ("ind",          in_w - out_w),
                ("squ",          squ),
                ("tb_a",         tb_a),      ("tb_s",       tb_s),
                ("da",           da),        ("ds",         ds),
                ("form",         form),
                ("streak",       streak),
                ("rank_mom",     rank_mom),
                ("surf_trans",   surf_trans),
                ("age_curve",    age_curve),
                ("sdi",          sdi),
                # NEU v19
                ("hot_form",     hot_form),
                ("surf_wr",      surf_wr),
                ("adaptabilitaet", adaptabilitaet),
                ("srb",          srb),
            ]

            for k, v in values:
                buf[f"{pre}_{k}"].append(v)

        w_g, l_g, w_tb, l_tb, is_dec = extrahiere_score_features(row["score"], best_of)

        h2h_historie[paar].append({
            "datum":   datum,
            "sieger":  w_id,
            "belag":   belag,
            "games_w": w_g,
            "games_l": l_g,
        })

        def make_entry(
            is_winner, ace, df_, svpt, first_in, first_won, second_won,
            bpsaved, bpfaced,
            opp_svpt, opp_first_in, opp_first_won, opp_second_won,
            opp_bpfaced, opp_bpsaved, tb_won, tb_played
        ):
            return {
                "datum":            datum,
                "aces":             ace,
                "dfs":              df_,
                "svpt":             svpt,
                "first_in":         first_in,
                "first_won":        first_won,
                "second_won":       second_won,
                "bp_saved":         bpsaved,
                "bp_faced":         bpfaced,
                "bp_converted":     opp_bpfaced - opp_bpsaved,
                "bp_opportunities": opp_bpfaced,
                "ret_pts_won":      opp_svpt - (opp_first_won + opp_second_won),
                "ret_pts_played":   opp_svpt,
                "minutes":          row["minutes"],
                "level":            level,
                "indoor":           indoor,
                "is_winner":        is_winner,
                "tb_won":           tb_won,
                "tb_played":        tb_played,
                "belag":            belag,
                "is_deciding":      bool(is_dec),
                "deciding_won":     1 if (is_dec and is_winner) else 0,
                "games_won":        w_g if is_winner else l_g,
                "games_lost":       l_g if is_winner else w_g,
                "is_ret":           is_ret,
            }

        spieler_historie[w_id].append(make_entry(
            True,
            row["w_ace"], row["w_df"], row["w_svpt"],
            row["w_1stIn"], row["w_1stWon"], row["w_2ndWon"],
            row["w_bpSaved"], row["w_bpFaced"],
            row["l_svpt"], row["l_1stIn"], row["l_1stWon"], row["l_2ndWon"],
            row["l_bpFaced"], row["l_bpSaved"],
            w_tb, w_tb + l_tb,
        ))

        spieler_historie[l_id].append(make_entry(
            False,
            row["l_ace"], row["l_df"], row["l_svpt"],
            row["l_1stIn"], row["l_1stWon"], row["l_2ndWon"],
            row["l_bpSaved"], row["l_bpFaced"],
            row["w_svpt"], row["w_1stIn"], row["w_1stWon"], row["w_2ndWon"],
            row["w_bpFaced"], row["w_bpSaved"],
            l_tb, w_tb + l_tb,
        ))

        w_eg_n, l_eg_n = update_elo(w_eg, l_eg, n_winner=w_n_g, n_loser=l_n_g)
        spieler_elo_global[w_id] = w_eg_n
        spieler_elo_global[l_id] = l_eg_n
        spieler_elo_matches[w_id] = w_n_g + 1
        spieler_elo_matches[l_id] = l_n_g + 1

        w_es_n, l_es_n = update_elo(w_es, l_es, n_winner=w_n_s, n_loser=l_n_s)
        spieler_elo_surface[belag][w_id] = w_es_n
        spieler_elo_surface[belag][l_id] = l_es_n
        spieler_elo_surface_matches[belag][w_id] = w_n_s + 1
        spieler_elo_surface_matches[belag][l_id] = l_n_s + 1

    print(f"\nFeature-Extraktion abgeschlossen ({total} Matches).")

    for c in cols:
        df_clean[c] = buf[c]

    rng = np.random.default_rng(RANDOM_SEED)
    sw  = rng.random(len(df_clean)) > 0.5

    def pick(if_swap, if_keep):
        return np.where(sw, df_clean[if_swap], df_clean[if_keep])

    def diff(w_col, l_col):
        p1 = np.where(sw, df_clean[l_col], df_clean[w_col])
        p2 = np.where(sw, df_clean[w_col], df_clean[l_col])
        return p1 - p2

    dm = pd.DataFrame(index=df_clean.index)

    dm["Points_Diff"]             = pick("loser_rank_points", "winner_rank_points") - pick("winner_rank_points", "loser_rank_points")
    dm["Rank_Diff"]               = pick("loser_rank", "winner_rank") - pick("winner_rank", "loser_rank")
    dm["physis_alter_diff"]       = pick("loser_age", "winner_age") - pick("winner_age", "loser_age")
    dm["physis_groesse_diff"]     = pick("loser_ht",  "winner_ht")  - pick("winner_ht",  "loser_ht")

    dm["H2H_Gesamt_Gewichtet"]    = np.where(sw, -df_clean["h2h_g"],  df_clean["h2h_g"])
    dm["H2H_Belag_Gewichtet"]     = np.where(sw, -df_clean["h2h_b"],  df_clean["h2h_b"])
    dm["H2H_Games_Dominanz"]      = np.where(sw, -df_clean["h2h_gd"], df_clean["h2h_gd"])

    dm["base_ass_quote_diff"]      = diff("w_b_ass",     "l_b_ass")
    dm["base_doppelfehler_diff"]   = diff("w_b_df",      "l_b_df")
    dm["base_bp_save_diff"]        = diff("w_b_bp",      "l_b_bp")
    dm["base_return_win_diff"]     = diff("w_b_ret",      "l_b_ret")
    dm["clutch_bp_convert_diff"]   = diff("w_b_bpc",     "l_b_bpc")
    dm["clutch_deciding_set_diff"] = diff("w_b_dec",     "l_b_dec")
    dm["base_1st_serve_pct_diff"]  = diff("w_b_1st_pct", "l_b_1st_pct")
    dm["base_1st_serve_won_diff"]  = diff("w_b_1st_won", "l_b_1st_won")
    dm["base_2nd_serve_won_diff"]  = diff("w_b_2nd_won", "l_b_2nd_won")
    dm["trend_perf_index_diff"]    = diff("w_trend",     "l_trend")
    dm["physis_ermuedung_min_diff"]= diff("w_erm_min",   "l_erm_min")
    dm["physis_ermuedung_cnt_diff"]= diff("w_erm_cnt",   "l_erm_cnt")
    dm["physis_inaktivitaet_tage_diff"] = diff("w_ina",  "l_ina")
    dm["elo_diff"]                 = diff("w_elo_g", "l_elo_g")
    dm["elo_surface_diff"]         = diff("w_elo_s", "l_elo_s")
    dm["kontext_level_erfahrung_diff"] = diff("w_lvl", "l_lvl")
    dm["kontext_indoor_vorteil_diff"]  = diff("w_ind", "l_ind")
    dm["kontext_sieg_qualitaet_diff"]  = diff("w_squ", "l_squ")
    dm["tb_rate_all_diff"]         = diff("w_tb_a", "l_tb_a")
    dm["tb_rate_surf_diff"]        = diff("w_tb_s", "l_tb_s")
    dm["dom_all_diff"]             = diff("w_da",   "l_da")
    dm["dom_surf_diff"]            = diff("w_ds",   "l_ds")
    dm["recent_form_diff"]         = diff("w_form",       "l_form")
    dm["streak_diff"]              = diff("w_streak",     "l_streak")
    dm["rank_momentum_diff"]       = diff("w_rank_mom",   "l_rank_mom")
    dm["surface_transition_diff"]  = diff("w_surf_trans", "l_surf_trans")
    dm["age_curve_diff"]           = diff("w_age_curve",  "l_age_curve")
    dm["sdi_diff"]                 = diff("w_sdi",        "l_sdi")

    # NEU v19: Neue Diff-Features
    dm["hot_form_diff"]            = diff("w_hot_form",        "l_hot_form")
    dm["surface_winrate_diff"]     = diff("w_surf_wr",         "l_surf_wr")
    dm["adaptabilitaet_diff"]      = diff("w_adaptabilitaet",  "l_adaptabilitaet")
    dm["srb_diff"]                 = diff("w_srb",             "l_srb")

    # Matchup-Features
    p1_ass = np.where(sw, df_clean["l_b_ass"], df_clean["w_b_ass"])
    p2_ass = np.where(sw, df_clean["w_b_ass"], df_clean["l_b_ass"])
    p1_ret = np.where(sw, df_clean["l_b_ret"], df_clean["w_b_ret"])
    p2_ret = np.where(sw, df_clean["w_b_ret"], df_clean["l_b_ret"])

    dm["matchup_p1_serve_v_p2_ret"] = p1_ass - p2_ret
    dm["matchup_p2_serve_v_p1_ret"] = p2_ass - p1_ret

    # NEU v19: Serve/Return-Verhältnis als absolutes Merkmal (nicht nur Differenz)
    dm["matchup_serve_return_ratio"] = (p1_ass + p2_ret) - (p2_ass + p1_ret)

    p1_hand = np.where(sw, df_clean["loser_hand"],  df_clean["winner_hand"])
    p2_hand = np.where(sw, df_clean["winner_hand"], df_clean["loser_hand"])

    lefty = np.zeros(len(df_clean))
    lefty[(p1_hand == "L") & (p2_hand == "R")] =  1
    lefty[(p1_hand == "R") & (p2_hand == "L")] = -1
    dm["stil_linkshaender_vorteil"] = lefty

    dm["P1_Hand"]       = p1_hand
    dm["P2_Hand"]       = p2_hand
    dm["P1_Entry"]      = np.where(sw, df_clean["loser_entry"],   df_clean["winner_entry"])
    dm["P2_Entry"]      = np.where(sw, df_clean["winner_entry"],  df_clean["loser_entry"])
    dm["Surface"]       = df_clean["surface"]
    dm["Tourney_Level"] = df_clean["tourney_level"]
    dm["P1_Won"]        = np.where(sw, 0, 1)

    dm = pd.get_dummies(
        dm,
        columns=["P1_Hand", "P2_Hand", "Surface", "Tourney_Level", "P1_Entry", "P2_Entry"],
        dtype=np.int8,
    )

    surface_grass = dm.get("Surface_Grass", pd.Series(0, index=dm.index))
    surface_clay  = dm.get("Surface_Clay",  pd.Series(0, index=dm.index))
    surface_hard  = dm.get("Surface_Hard",  pd.Series(0, index=dm.index))
    indoor_flag   = df_clean["indoor"]

    # Interaktions-Features (alt + neu)
    dm["interaktion_ass_gras"]         = diff("w_b_ass", "l_b_ass") * surface_grass.values
    dm["interaktion_ass_clay"]         = diff("w_b_ass", "l_b_ass") * surface_clay.values
    dm["interaktion_groesse_gras"]     = dm["physis_groesse_diff"]  * surface_grass.values
    dm["interaktion_ass_indoor"]       = diff("w_b_ass", "l_b_ass") * indoor_flag.values
    dm["interaktion_lefty_clay"]       = dm["stil_linkshaender_vorteil"] * surface_clay.values
    dm["interaktion_elo_clay"]         = dm["elo_surface_diff"]     * surface_clay.values
    dm["interaktion_fatigue_hard"]     = dm["physis_ermuedung_min_diff"] * surface_hard.values
    dm["interaktion_form_clay"]        = dm["recent_form_diff"]     * surface_clay.values
    dm["interaktion_form_gras"]        = dm["recent_form_diff"]     * surface_grass.values
    dm["interaktion_sdi_gras"]         = dm["sdi_diff"]             * surface_grass.values
    dm["interaktion_sdi_hard"]         = dm["sdi_diff"]             * surface_hard.values
    dm["interaktion_streak_elo"]       = dm["streak_diff"]          * dm["elo_diff"]
    dm["interaktion_surf_trans_clay"]  = dm["surface_transition_diff"] * surface_clay.values

    # NEU v19: Neue Interaktionen
    dm["interaktion_hot_form_elo"]     = dm["hot_form_diff"]        * dm["elo_diff"]
    dm["interaktion_surf_wr_clay"]     = dm["surface_winrate_diff"] * surface_clay.values
    dm["interaktion_surf_wr_gras"]     = dm["surface_winrate_diff"] * surface_grass.values
    dm["interaktion_adapt_elo"]        = dm["adaptabilitaet_diff"]  * dm["elo_surface_diff"]
    dm["interaktion_srb_hard"]         = dm["srb_diff"]             * surface_hard.values
    dm["interaktion_srb_clay"]         = dm["srb_diff"]             * surface_clay.values
    dm["interaktion_h2h_elo"]          = dm["H2H_Gesamt_Gewichtet"] * dm["elo_diff"]
    dm["interaktion_fatigue_clay"]     = dm["physis_ermuedung_min_diff"] * surface_clay.values

    print("Datenstrukturierung abgeschlossen!")
    print(f"  → {len(dm.columns)} Features (inkl. Dummy-Spalten)")

    return (
        dm,
        spieler_elo_global,
        spieler_elo_surface,
        spieler_historie,
        h2h_historie,
        spieler_namen,
        spieler_info_historie,
    )


# ════════════════════════════════════════════════════════════
#  MODELLTRAINING
# ════════════════════════════════════════════════════════════

def _erstelle_basis_modell(params: dict) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter          = params.get("max_iter",          500),
        learning_rate     = params.get("learning_rate",     0.05),
        max_depth         = params.get("max_depth",         7),
        l2_regularization = params.get("l2_regularization", 0.1),
        min_samples_leaf  = params.get("min_samples_leaf",  20),
        random_state      = RANDOM_SEED,
    )


def optimiere_hyperparameter(X_train, y_train, n_trials=60) -> dict:
    """
    NEU v19: Mehr Trials (60), breiteren Suchraum, pruning aktiviert.
    """
    print(f"\n[OPTUNA] Starte Hyperparameter-Optimierung ({n_trials} Trials)...")

    tscv = TimeSeriesSplit(n_splits=4)   # NEU: 4 statt 3 Folds

    def objective(trial):
        params = {
            "max_iter":          trial.suggest_int("max_iter",          150, 1000),
            "learning_rate":     trial.suggest_float("learning_rate",   0.005, 0.20, log=True),
            "max_depth":         trial.suggest_int("max_depth",         3, 12),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 2.0),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf",  5, 80),
        }

        scores = []
        for fold_i, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
            m = _erstelle_basis_modell(params)
            m.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            prob = m.predict_proba(X_train.iloc[val_idx])[:, 1]
            fold_loss = log_loss(y_train.iloc[val_idx], prob)
            scores.append(fold_loss)

            # Pruning: schlechte Trials früh abbrechen
            trial.report(np.mean(scores), fold_i)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return np.mean(scores)

    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    pruner  = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    study   = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    beste = study.best_params
    print(f"[OPTUNA] Beste Parameter: {beste}")
    print(f"[OPTUNA] Bester CV-LogLoss: {study.best_value:.4f}")
    return beste


def rollende_kreuzvalidierung(X, y, n_splits=5):
    print(f"\n[ROLLING-CV] {n_splits}-fache Zeitreihen-Kreuzvalidierung...")
    tscv     = TimeSeriesSplit(n_splits=n_splits)
    acc_list = []
    ll_list  = []
    br_list  = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        m = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=7,
            l2_regularization=0.1, random_state=RANDOM_SEED
        )
        m.fit(X.iloc[train_idx], y.iloc[train_idx])
        pred_cls  = m.predict(X.iloc[val_idx])
        pred_prob = m.predict_proba(X.iloc[val_idx])[:, 1]

        acc = accuracy_score(y.iloc[val_idx], pred_cls)
        ll  = log_loss(y.iloc[val_idx], pred_prob)
        br  = brier_score_loss(y.iloc[val_idx], pred_prob)

        acc_list.append(acc)
        ll_list.append(ll)
        br_list.append(br)
        print(f"  Fold {fold}: Acc={acc*100:.2f}%  LogLoss={ll:.4f}  Brier={br:.4f}")

    print(f"\n  ∅ Accuracy:    {np.mean(acc_list)*100:.2f}% ± {np.std(acc_list)*100:.2f}%")
    print(f"  ∅ Log Loss:    {np.mean(ll_list):.4f} ± {np.std(ll_list):.4f}")
    print(f"  ∅ Brier Score: {np.mean(br_list):.4f} ± {np.std(br_list):.4f}")


def zeige_feature_importance(modell, feature_spalten, top_n=25):
    try:
        if isinstance(modell, EnsembleModell):
            basis = modell.modelle[0].calibrated_classifiers_[0].estimator
        else:
            basis = modell.calibrated_classifiers_[0].estimator

        imp     = basis.feature_importances_
        feat_df = pd.DataFrame({"Feature": feature_spalten, "Importance": imp})
        feat_df = feat_df.sort_values("Importance", ascending=False).head(top_n)

        print(f"\n─── TOP-{top_n} FEATURE IMPORTANCE ──────────────")
        for _, r in feat_df.iterrows():
            balken = "█" * int(r["Importance"] * 400)
            print(f"  {r['Feature']:<50s}  {r['Importance']:.4f}  {balken}")
        print("─" * 65)
    except Exception as e:
        print(f"[Feature Importance] Nicht verfügbar: {e}")


def _optimiere_ensemble_gewichte(modelle, X_val, y_val) -> list:
    """
    NEU v19: Automatische Gewichtungsoptimierung via Grid-Search auf Validierungsset.
    Minimiert Log-Loss auf dem Hold-Out-Validierungssatz.
    """
    if len(modelle) < 2:
        return [1.0]

    beste_ll    = float("inf")
    bestes_w    = [1.0 / len(modelle)] * len(modelle)

    # Vorab Wahrscheinlichkeiten berechnen (effizienter)
    alle_probs = [m.predict_proba(X_val)[:, 1] for m in modelle]

    schritte = np.arange(0.0, 1.01, 0.05)
    for w0 in schritte:
        w1 = 1.0 - w0
        if w1 < 0:
            continue
        probs = w0 * alle_probs[0] + w1 * alle_probs[1]
        probs = np.clip(probs, 1e-7, 1 - 1e-7)
        ll    = log_loss(y_val, probs)
        if ll < beste_ll:
            beste_ll  = ll
            bestes_w  = [w0, w1]

    print(f"[ENSEMBLE] Optimale Gewichte: HGBC={bestes_w[0]:.2f} / LGB={bestes_w[1]:.2f}"
          f"  (LogLoss Val: {beste_ll:.4f})")
    return bestes_w


def _trainiere_und_kalibriere(X_train, y_train, X_calib, y_calib, params: dict):
    basis  = _erstelle_basis_modell(params)
    basis.fit(X_train, y_train)
    modell = CalibratedClassifierCV(
        estimator=FrozenEstimator(basis),
        method="isotonic",
    )
    modell.fit(X_calib, y_calib)
    return modell


def trainiere_modell(df, mit_tuning: bool = False):
    print("\nStarte Modelltraining...")

    if df is None or len(df) < 1000:
        raise ValueError("Zu wenige Trainingsdaten: mindestens 1000 Matches erwartet.")

    X = df.drop("P1_Won", axis=1)
    y = df["P1_Won"]

    rollende_kreuzvalidierung(X, y, n_splits=5)

    train_end = int(len(df) * 0.70)
    calib_end = int(len(df) * 0.85)

    X_train = X.iloc[:train_end]
    X_calib = X.iloc[train_end:calib_end]
    X_test  = X.iloc[calib_end:]
    y_train = y.iloc[:train_end]
    y_calib = y.iloc[train_end:calib_end]
    y_test  = y.iloc[calib_end:]

    print(f"\nTraining: {len(X_train)} | Kalibrierung: {len(X_calib)} | Test: {len(X_test)}")

    if mit_tuning and OPTUNA_VERFUEGBAR:
        beste_params = optimiere_hyperparameter(X_train, y_train, n_trials=60)
    else:
        if mit_tuning and not OPTUNA_VERFUEGBAR:
            print("[TUNING] Optuna nicht installiert – nutze Standardparameter.")
        beste_params = {}

    hgbc_modell = _trainiere_und_kalibriere(X_train, y_train, X_calib, y_calib, beste_params)

    if LGB_VERFUEGBAR:
        print("\n[ENSEMBLE] Trainiere LightGBM-Modell...")
        lgb_basis = lgb.LGBMClassifier(
            n_estimators      = beste_params.get("max_iter",          500),
            learning_rate     = beste_params.get("learning_rate",     0.05),
            max_depth         = beste_params.get("max_depth",         7),
            min_child_samples = beste_params.get("min_samples_leaf",  20),
            reg_lambda        = beste_params.get("l2_regularization", 0.1),
            random_state      = RANDOM_SEED,
            verbose           = -1,
        )
        lgb_basis.fit(X_train, y_train)
        lgb_kal = CalibratedClassifierCV(
            estimator=FrozenEstimator(lgb_basis),
            method="isotonic",
        )
        lgb_kal.fit(X_calib, y_calib)

        # NEU v19: Gewichte automatisch optimieren
        opt_gewichte = _optimiere_ensemble_gewichte(
            [hgbc_modell, lgb_kal], X_calib, y_calib
        )
        modell = EnsembleModell([hgbc_modell, lgb_kal], gewichte=opt_gewichte)
        print(f"[ENSEMBLE] HGBC ({opt_gewichte[0]:.0%}) + LightGBM ({opt_gewichte[1]:.0%}) kombiniert")
    else:
        modell = hgbc_modell
        print("[INFO] LightGBM nicht installiert – nur HGBC aktiv.")
        print("       Tipp: 'pip install lightgbm' für Ensemble-Verbesserung.")

    pred_class = modell.predict(X_test)
    pred_proba = modell.predict_proba(X_test)[:, 1]

    acc   = accuracy_score(y_test, pred_class)
    ll    = log_loss(y_test, pred_proba)
    brier = brier_score_loss(y_test, pred_proba)

    print("\n─── FINAL-MODELL (Hold-Out-Test) ─────────────")
    print(f"  Accuracy:     {acc * 100:.2f}%")
    print(f"  Log Loss:     {ll:.4f}")
    print(f"  Brier Score:  {brier:.4f}")
    if LGB_VERFUEGBAR:
        print("  Typ:          HGBC + LightGBM Ensemble (auto-gewichtet)")
    print("──────────────────────────────────────────────")

    zeige_feature_importance(modell, list(X.columns), top_n=25)

    return modell


# ════════════════════════════════════════════════════════════
#  SPEICHERN / LADEN
# ════════════════════════════════════════════════════════════

def speichere_zustand(
    spieler_elo_global, spieler_elo_surface,
    spieler_historie, h2h_historie,
    spieler_namen, spieler_info_historie,
    feature_spalten, datei=ZUSTAND_DATEI,
):
    zustand = {
        "elo_global":            spieler_elo_global,
        "elo_surface":           spieler_elo_surface,
        "historie":              spieler_historie,
        "h2h":                   h2h_historie,
        "spieler_namen":         spieler_namen,
        "spieler_info_historie": spieler_info_historie,
        "feature_spalten":       feature_spalten,
        "code_hash":             berechne_code_hash(),
    }
    with open(datei, "wb") as f:
        pickle.dump(zustand, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[ZUSTAND] Gespeichert → '{datei}'")


def lade_zustand(datei=ZUSTAND_DATEI):
    with open(datei, "rb") as f:
        return pickle.load(f)


def speichere_modell(modell, datei=MODELL_DATEI):
    with open(datei, "wb") as f:
        pickle.dump(modell, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[MODELL] Gespeichert → '{datei}'")


def lade_modell(datei=MODELL_DATEI):
    with open(datei, "rb") as f:
        return pickle.load(f)


# ════════════════════════════════════════════════════════════
#  SPIELER-SUCHE
# ════════════════════════════════════════════════════════════

def finde_id_von_name(name, spieler_namen):
    suchname = normalisiere_text(name).lower()

    for pid, pname in spieler_namen.items():
        if normalisiere_text(pname).lower() == suchname:
            return pid

    treffer = [
        (pid, pname)
        for pid, pname in spieler_namen.items()
        if suchname in normalisiere_text(pname).lower()
    ]

    if len(treffer) == 1:
        return treffer[0][0]
    if len(treffer) > 1:
        print(f"\nMehrere Spieler gefunden für '{name}':")
        for pid, pname in treffer[:25]:
            print(f"  {pid}: {pname}")
        raise ValueError("Name nicht eindeutig. Bitte vollständigen Namen eingeben.")

    raise ValueError(f"Spieler nicht gefunden: {name}")


def hole_letzte_spieler_info(pid, zustand, aktuelles_datum):
    infos = zustand.get("spieler_info_historie", {}).get(pid, [])

    if not infos:
        return {"hand": "U", "age": 25.0, "ht": 185.0, "rank": 100.0, "rank_points": 1000.0}

    datum        = pd.Timestamp(aktuelles_datum)
    infos_vorher = [i for i in infos if (datum - i["datum"]).days >= 0]
    letzte       = infos_vorher[-1] if infos_vorher else infos[-1]

    age = zahl_oder_default(letzte.get("age"), 25.0)
    if "datum" in letzte and pd.notna(letzte["datum"]):
        age += max((datum - letzte["datum"]).days, 0) / 365.25

    return {
        "hand":        normalisiere_hand(letzte.get("hand", "U")),
        "age":         zahl_oder_default(age, 25.0),
        "ht":          zahl_oder_default(letzte.get("ht"), 185.0),
        "rank":        zahl_oder_default(letzte.get("rank"), 100.0),
        "rank_points": zahl_oder_default(letzte.get("rank_points"), 1000.0),
    }


# ════════════════════════════════════════════════════════════
#  FEATURE-BERECHNUNG FÜR VORHERSAGE
# ════════════════════════════════════════════════════════════

def get_spieler_features(pid, hist, datum, belag, level, indoor, qualitaets_skalar,
                          info_hist=None, alter=25.0):
    hist_v = matches_vor_datum(hist, datum)

    (b_ass, b_df, b_bp, b_ret, b_bpc, b_dec, _,
     b_1st_pct, b_1st_won, b_2nd_won) = berechne_spieler_stats(hist_v, datum, 730)

    (m_ass, m_df, m_bp, m_ret, m_bpc, _, _,
     _, _, _) = berechne_spieler_stats(hist_v, datum, 28)

    erm_min, erm_cnt = berechne_ermuedung(hist_v, datum, 7)
    tb_a, tb_s       = berechne_tb_stats(hist_v, datum, belag, 730)
    da, ds           = berechne_game_dominanz(hist_v, datum, belag, 365)

    ina   = (datum - hist_v[-1]["datum"]).days if hist_v else 90
    trend = (
        (m_ass - b_ass) - (m_df - b_df) +
        (m_bp  - b_bp)  + (m_ret - b_ret) + (m_bpc - b_bpc)
    )
    lvl_erf = sum(1 for m in hist_v if m["level"] == str(level).upper())

    in_m  = [m for m in hist_v if m["indoor"] == 1]
    out_m = [m for m in hist_v if m["indoor"] == 0]
    in_w  = sum(1 for m in in_m  if m["is_winner"]) / len(in_m)  if in_m  else 0.0
    out_w = sum(1 for m in out_m if m["is_winner"]) / len(out_m) if out_m else 0.0

    squ = sum(
        qualitaets_skalar.get(m["level"], 1)
        for m in hist_v
        if m["is_winner"] and (datum - m["datum"]).days <= 365
    )

    form         = berechne_recent_form(hist_v, datum)
    streak       = berechne_streak(hist_v, datum)
    rank_mom     = berechne_ranking_momentum(info_hist or [], datum, 90)
    surf_trans   = berechne_surface_transition(hist_v, datum, belag)
    age_curve    = berechne_age_curve(alter)
    sdi          = berechne_sdi(b_1st_pct, b_1st_won, b_2nd_won)

    # NEU v19
    hot_form       = berechne_hot_streak_form(hist_v, datum)
    surf_wr        = berechne_surface_winrate(hist_v, datum, belag, 730)
    adaptabilitaet = berechne_adaptabilitaet(hist_v, datum, belag, 365)
    srb            = berechne_serve_return_balance(b_ass, b_df, b_bp, b_ret)

    return dict(
        b_ass=b_ass, b_df=b_df, b_bp=b_bp, b_ret=b_ret,
        b_bpc=b_bpc, b_dec=b_dec,
        b_1st_pct=b_1st_pct, b_1st_won=b_1st_won, b_2nd_won=b_2nd_won,
        trend=trend, erm_min=erm_min, erm_cnt=erm_cnt, ina=ina,
        lvl=lvl_erf, ind=in_w - out_w, squ=squ,
        tb_a=tb_a, tb_s=tb_s, da=da, ds=ds,
        form=form, streak=streak, rank_mom=rank_mom,
        surf_trans=surf_trans, age_curve=age_curve, sdi=sdi,
        hot_form=hot_form, surf_wr=surf_wr,
        adaptabilitaet=adaptabilitaet, srb=srb,
    )


# ════════════════════════════════════════════════════════════
#  VORHERSAGE
# ════════════════════════════════════════════════════════════

def vorhersage_match(
    p1_id, p2_id, surface, tourney_level, indoor,
    zustand, modell,
    p1_hand="R", p2_hand="R",
    p1_entry="DIR", p2_entry="DIR",
    p1_rank_points=1000, p2_rank_points=1000,
    p1_rank=100, p2_rank=100,
    p1_age=25.0, p2_age=25.0,
    p1_ht=185.0, p2_ht=185.0,
    aktuelles_datum=None,
):
    p1_id    = normalisiere_spieler_id(p1_id)
    p2_id    = normalisiere_spieler_id(p2_id)
    p1_hand  = normalisiere_hand(p1_hand)
    p2_hand  = normalisiere_hand(p2_hand)
    p1_entry = normalisiere_entry(p1_entry)
    p2_entry = normalisiere_entry(p2_entry)

    p1_rank_points = zahl_oder_default(p1_rank_points, 1000.0)
    p2_rank_points = zahl_oder_default(p2_rank_points, 1000.0)
    p1_rank  = zahl_oder_default(p1_rank,  100.0)
    p2_rank  = zahl_oder_default(p2_rank,  100.0)
    p1_age   = zahl_oder_default(p1_age,   25.0)
    p2_age   = zahl_oder_default(p2_age,   25.0)
    p1_ht    = zahl_oder_default(p1_ht,   185.0)
    p2_ht    = zahl_oder_default(p2_ht,   185.0)

    if aktuelles_datum is None:
        aktuelles_datum = pd.Timestamp(datetime.today())
    else:
        aktuelles_datum = pd.Timestamp(aktuelles_datum)

    elo_g   = zustand["elo_global"]
    elo_s   = zustand["elo_surface"]
    hists   = zustand["historie"]
    h2h     = zustand["h2h"]
    feat_sp = zustand["feature_spalten"]
    info_h  = zustand.get("spieler_info_historie", {})

    belag      = normalisiere_belag(surface)
    level      = normalisiere_level(tourney_level)
    indoor_val = normalisiere_indoor(indoor)

    p1_eg = elo_g.get(p1_id, 1500.0)
    p2_eg = elo_g.get(p2_id, 1500.0)
    p1_es = elo_s.get(belag, {}).get(p1_id, 1500.0)
    p2_es = elo_s.get(belag, {}).get(p2_id, 1500.0)

    p1 = get_spieler_features(
        p1_id, hists.get(p1_id, []), aktuelles_datum,
        belag, level, indoor_val, QUALITAETS_SKALAR,
        info_hist=info_h.get(p1_id, []), alter=p1_age,
    )
    p2 = get_spieler_features(
        p2_id, hists.get(p2_id, []), aktuelles_datum,
        belag, level, indoor_val, QUALITAETS_SKALAR,
        info_hist=info_h.get(p2_id, []), alter=p2_age,
    )

    paar  = tuple(sorted([p1_id, p2_id]))
    h2h_g = h2h_b = h2h_gd = 0.0
    n     = 0

    for d in h2h.get(paar, []):
        t = (aktuelles_datum - d["datum"]).days
        if t <= 0:
            continue
        g = np.exp(-ZERFALLS_KONSTANTE * t)
        s = 1 if d["sieger"] == p1_id else -1
        h2h_g  += s * g
        h2h_gd += s * (d["games_w"] - d["games_l"])
        if d["belag"] == belag:
            h2h_b += s * g
        n += 1

    is_grass    = 1 if belag == "Grass"  else 0
    is_clay     = 1 if belag == "Clay"   else 0
    is_hard     = 1 if belag == "Hard"   else 0
    ass_diff    = p1["b_ass"]    - p2["b_ass"]
    form_diff   = p1["form"]     - p2["form"]
    sdi_diff    = p1["sdi"]      - p2["sdi"]
    streak_diff = p1["streak"]   - p2["streak"]
    elo_diff    = p1_eg          - p2_eg
    hot_form_diff = p1["hot_form"] - p2["hot_form"]
    srb_diff    = p1["srb"]      - p2["srb"]

    row = {
        "Points_Diff":                   p1_rank_points - p2_rank_points,
        "Rank_Diff":                     p1_rank        - p2_rank,
        "physis_alter_diff":             p1_age         - p2_age,
        "physis_groesse_diff":           p1_ht          - p2_ht,
        "H2H_Gesamt_Gewichtet":          h2h_g,
        "H2H_Belag_Gewichtet":           h2h_b,
        "H2H_Games_Dominanz":            h2h_gd / n if n > 0 else 0.0,
        "base_ass_quote_diff":           p1["b_ass"]    - p2["b_ass"],
        "base_doppelfehler_diff":        p1["b_df"]     - p2["b_df"],
        "base_bp_save_diff":             p1["b_bp"]     - p2["b_bp"],
        "base_return_win_diff":          p1["b_ret"]    - p2["b_ret"],
        "clutch_bp_convert_diff":        p1["b_bpc"]    - p2["b_bpc"],
        "clutch_deciding_set_diff":      p1["b_dec"]    - p2["b_dec"],
        "base_1st_serve_pct_diff":       p1["b_1st_pct"] - p2["b_1st_pct"],
        "base_1st_serve_won_diff":       p1["b_1st_won"] - p2["b_1st_won"],
        "base_2nd_serve_won_diff":       p1["b_2nd_won"] - p2["b_2nd_won"],
        "matchup_p1_serve_v_p2_ret":     p1["b_ass"]    - p2["b_ret"],
        "matchup_p2_serve_v_p1_ret":     p2["b_ass"]    - p1["b_ret"],
        "matchup_serve_return_ratio":    (p1["b_ass"] + p2["b_ret"]) - (p2["b_ass"] + p1["b_ret"]),
        "trend_perf_index_diff":         p1["trend"]    - p2["trend"],
        "physis_ermuedung_min_diff":     p1["erm_min"]  - p2["erm_min"],
        "physis_ermuedung_cnt_diff":     p1["erm_cnt"]  - p2["erm_cnt"],
        "physis_inaktivitaet_tage_diff": p1["ina"]      - p2["ina"],
        "elo_diff":                      p1_eg          - p2_eg,
        "elo_surface_diff":              p1_es          - p2_es,
        "kontext_level_erfahrung_diff":  p1["lvl"]      - p2["lvl"],
        "kontext_indoor_vorteil_diff":   p1["ind"]      - p2["ind"],
        "kontext_sieg_qualitaet_diff":   p1["squ"]      - p2["squ"],
        "tb_rate_all_diff":              p1["tb_a"]     - p2["tb_a"],
        "tb_rate_surf_diff":             p1["tb_s"]     - p2["tb_s"],
        "dom_all_diff":                  p1["da"]       - p2["da"],
        "dom_surf_diff":                 p1["ds"]       - p2["ds"],
        "recent_form_diff":              form_diff,
        "streak_diff":                   streak_diff,
        "rank_momentum_diff":            p1["rank_mom"] - p2["rank_mom"],
        "surface_transition_diff":       p1["surf_trans"] - p2["surf_trans"],
        "age_curve_diff":                p1["age_curve"] - p2["age_curve"],
        "sdi_diff":                      sdi_diff,
        # NEU v19
        "hot_form_diff":                 hot_form_diff,
        "surface_winrate_diff":          p1["surf_wr"]       - p2["surf_wr"],
        "adaptabilitaet_diff":           p1["adaptabilitaet"] - p2["adaptabilitaet"],
        "srb_diff":                      srb_diff,
        # Interaktionen
        "stil_linkshaender_vorteil": (
            1 if (p1_hand == "L" and p2_hand == "R") else
           -1 if (p1_hand == "R" and p2_hand == "L") else 0
        ),
        "interaktion_ass_gras":          ass_diff    * is_grass,
        "interaktion_ass_clay":          ass_diff    * is_clay,
        "interaktion_groesse_gras":      (p1_ht - p2_ht) * is_grass,
        "interaktion_ass_indoor":        ass_diff    * indoor_val,
        "interaktion_lefty_clay": (
            (1 if (p1_hand == "L" and p2_hand == "R") else
            -1 if (p1_hand == "R" and p2_hand == "L") else 0) * is_clay
        ),
        "interaktion_elo_clay":          (p1_es - p2_es) * is_clay,
        "interaktion_fatigue_hard":      (p1["erm_min"] - p2["erm_min"]) * is_hard,
        "interaktion_form_clay":         form_diff   * is_clay,
        "interaktion_form_gras":         form_diff   * is_grass,
        "interaktion_sdi_gras":          sdi_diff    * is_grass,
        "interaktion_sdi_hard":          sdi_diff    * is_hard,
        "interaktion_streak_elo":        streak_diff * elo_diff,
        "interaktion_surf_trans_clay":   (p1["surf_trans"] - p2["surf_trans"]) * is_clay,
        # NEU v19
        "interaktion_hot_form_elo":      hot_form_diff * elo_diff,
        "interaktion_surf_wr_clay":      (p1["surf_wr"] - p2["surf_wr"]) * is_clay,
        "interaktion_surf_wr_gras":      (p1["surf_wr"] - p2["surf_wr"]) * is_grass,
        "interaktion_adapt_elo":         (p1["adaptabilitaet"] - p2["adaptabilitaet"]) * (p1_es - p2_es),
        "interaktion_srb_hard":          srb_diff    * is_hard,
        "interaktion_srb_clay":          srb_diff    * is_clay,
        "interaktion_h2h_elo":           h2h_g       * elo_diff,
        "interaktion_fatigue_clay":      (p1["erm_min"] - p2["erm_min"]) * is_clay,
    }

    df_in = pd.DataFrame([row])

    setze_dummy_spalten(df_in, feat_sp, "P1_Hand_",       p1_hand)
    setze_dummy_spalten(df_in, feat_sp, "P2_Hand_",       p2_hand)
    setze_dummy_spalten(df_in, feat_sp, "Surface_",       belag)
    setze_dummy_spalten(df_in, feat_sp, "Tourney_Level_", level)
    setze_dummy_spalten(df_in, feat_sp, "P1_Entry_",      p1_entry)
    setze_dummy_spalten(df_in, feat_sp, "P2_Entry_",      p2_entry)

    for col in feat_sp:
        if col not in df_in.columns:
            df_in[col] = 0

    df_in = df_in[feat_sp]

    prob = modell.predict_proba(df_in)[0]
    return float(prob[1]), float(prob[0])


# ════════════════════════════════════════════════════════════
#  QUOTE ANALYSE  (vereinfacht, max. 3 Quellen)
# ════════════════════════════════════════════════════════════

def analysiere_quoten(p1_name, p2_name, p1_prob, p2_prob, quoten_liste: list):
    if not quoten_liste:
        return

    sep = "═" * 75

    print(f"\n{sep}")
    print("  QUOTEN-ANALYSE")
    print(f"  {p1_name} vs. {p2_name}")
    print(sep)

    faire_p1_liste = []
    faire_p2_liste = []

    print(f"  {'Buchmacher':18s} {'Quote P1':>10s} {'Quote P2':>10s} {'Fair P1':>10s} {'Fair P2':>10s} {'Vig':>8s}")
    print("─" * 75)

    for buch in quoten_liste:
        q1 = buch["q1"]
        q2 = buch["q2"]

        imp1 = 1.0 / q1
        imp2 = 1.0 / q2
        overround = imp1 + imp2
        vig = (overround - 1.0) * 100

        fair_p1 = imp1 / overround
        fair_p2 = imp2 / overround

        faire_p1_liste.append(fair_p1)
        faire_p2_liste.append(fair_p2)

        print(
            f"  {buch['name']:18s} "
            f"{q1:>10.2f} {q2:>10.2f} "
            f"{fair_p1*100:>9.1f}% {fair_p2*100:>9.1f}% "
            f"{vig:>7.1f}%"
        )

    consensus_p1 = np.mean(faire_p1_liste)
    consensus_p2 = np.mean(faire_p2_liste)

    fair_quote_p1 = 1.0 / consensus_p1
    fair_quote_p2 = 1.0 / consensus_p2

    edge_p1 = (p1_prob - consensus_p1) * 100
    edge_p2 = (p2_prob - consensus_p2) * 100

    print("─" * 75)
    print(f"  {'Consensus fair':18s} {'':>10s} {'':>10s} {consensus_p1*100:>9.1f}% {consensus_p2*100:>9.1f}%")
    print(f"  {'Faire Quote':18s} {fair_quote_p1:>10.2f} {fair_quote_p2:>10.2f}")
    print()
    print(f"  Modell:")
    print(f"    {p1_name}: {p1_prob*100:.1f}%")
    print(f"    {p2_name}: {p2_prob*100:.1f}%")
    print()
    print(f"  Edge gegen faire Buchmacher-Wahrscheinlichkeit:")
    print(f"    {p1_name}: {edge_p1:+.1f}%")
    print(f"    {p2_name}: {edge_p2:+.1f}%")

    best_q1 = max(b["q1"] for b in quoten_liste)
    best_q2 = max(b["q2"] for b in quoten_liste)

    best_buch_p1 = next(b["name"] for b in quoten_liste if b["q1"] == best_q1)
    best_buch_p2 = next(b["name"] for b in quoten_liste if b["q2"] == best_q2)

    edge_best_p1 = (p1_prob - (1.0 / best_q1)) * 100
    edge_best_p2 = (p2_prob - (1.0 / best_q2)) * 100

    print()
    print("  Beste eingegebene Quote:")
    print(f"    {p1_name}: {best_q1:.2f} bei {best_buch_p1} → Edge ungefiltert: {edge_best_p1:+.1f}%")
    print(f"    {p2_name}: {best_q2:.2f} bei {best_buch_p2} → Edge ungefiltert: {edge_best_p2:+.1f}%")

    print(sep + "\n")


def vorhersage_einfach(
    p1_name, p2_name, surface, tourney_level, indoor,
    zustand, modell,
    aktuelles_datum=None,
    quoten_liste=None,
):
    if aktuelles_datum is None:
        aktuelles_datum = pd.Timestamp(datetime.today())
    else:
        aktuelles_datum = pd.Timestamp(aktuelles_datum)

    p1_id = finde_id_von_name(p1_name, zustand["spieler_namen"])
    p2_id = finde_id_von_name(p2_name, zustand["spieler_namen"])

    p1_info  = hole_letzte_spieler_info(p1_id, zustand, aktuelles_datum)
    p2_info  = hole_letzte_spieler_info(p2_id, zustand, aktuelles_datum)
    echter_p1 = zustand["spieler_namen"].get(p1_id, p1_name)
    echter_p2 = zustand["spieler_namen"].get(p2_id, p2_name)

    belag_norm = normalisiere_belag(surface)
    info_h     = zustand.get("spieler_info_historie", {})

    hist_p1   = zustand["historie"].get(p1_id, [])
    hist_p2   = zustand["historie"].get(p2_id, [])
    form_p1   = berechne_recent_form(hist_p1, aktuelles_datum)
    form_p2   = berechne_recent_form(hist_p2, aktuelles_datum)
    streak_p1 = berechne_streak(hist_p1, aktuelles_datum)
    streak_p2 = berechne_streak(hist_p2, aktuelles_datum)
    trans_p1  = berechne_surface_transition(hist_p1, aktuelles_datum, belag_norm)
    trans_p2  = berechne_surface_transition(hist_p2, aktuelles_datum, belag_norm)
    # NEU v19: Hot Form und Surface Winrate anzeigen
    hot_p1    = berechne_hot_streak_form(hist_p1, aktuelles_datum)
    hot_p2    = berechne_hot_streak_form(hist_p2, aktuelles_datum)
    swr_p1    = berechne_surface_winrate(hist_p1, aktuelles_datum, belag_norm, 730)
    swr_p2    = berechne_surface_winrate(hist_p2, aktuelles_datum, belag_norm, 730)

    def streak_label(s):
        if s > 0:
            return f"+{s}W"
        elif s < 0:
            return f"{abs(s)}L"
        return "—"

    print("\n[VORHERSAGE]")
    print(f"  {echter_p1} vs. {echter_p2}")
    print(f"  Datum: {aktuelles_datum.date()}")
    print(f"  Belag: {belag_norm} | Level: {normalisiere_level(tourney_level)} | Indoor: {normalisiere_indoor(indoor)}")
    print()
    print(f"  {'Spieler':32s}  {echter_p1:>14s}   {echter_p2:>14s}")
    print(f"  {'Hand / Alter / Größe':32s}  "
          f"{p1_info['hand']} / {p1_info['age']:.0f}J / {p1_info['ht']:.0f}cm      "
          f"{p2_info['hand']} / {p2_info['age']:.0f}J / {p2_info['ht']:.0f}cm")
    print(f"  {'Rang / Punkte':32s}  "
          f"{p1_info['rank']:.0f} / {p1_info['rank_points']:.0f}            "
          f"{p2_info['rank']:.0f} / {p2_info['rank_points']:.0f}")
    print(f"  {'Recent Form (60d exp.)':32s}  "
          f"{form_p1*100:.1f}%              {form_p2*100:.1f}%")
    print(f"  {'Hot Form (21d exp.)':32s}  "
          f"{hot_p1*100:.1f}%              {hot_p2*100:.1f}%")
    print(f"  {'Siegquote auf {}'.format(belag_norm):32s}  "
          f"{swr_p1*100:.1f}%              {swr_p2*100:.1f}%")
    print(f"  {'Streak':32s}  "
          f"{streak_label(streak_p1):>14s}   {streak_label(streak_p2):>14s}")
    if trans_p1 > 0 or trans_p2 > 0:
        print(f"  {'Tage seit letztem {}-Match'.format(belag_norm):32s}  "
              f"{trans_p1:>14d}   {trans_p2:>14d}")

    p1_prob, p2_prob = vorhersage_match(
        p1_id=p1_id, p2_id=p2_id,
        surface=surface, tourney_level=tourney_level, indoor=indoor,
        zustand=zustand, modell=modell,
        p1_hand=p1_info["hand"], p2_hand=p2_info["hand"],
        p1_rank_points=p1_info["rank_points"], p2_rank_points=p2_info["rank_points"],
        p1_rank=p1_info["rank"],               p2_rank=p2_info["rank"],
        p1_age=p1_info["age"],                 p2_age=p2_info["age"],
        p1_ht=p1_info["ht"],                   p2_ht=p2_info["ht"],
        aktuelles_datum=aktuelles_datum,
    )

    konfidenz_label, konfidenz_sterne = berechne_konfidenz_level(p1_prob)
    favorit = echter_p1 if p1_prob >= 0.5 else echter_p2

    print(f"\n  Modell-Wahrscheinlichkeit:")
    print(f"    {echter_p1}: {p1_prob * 100:.1f}%")
    print(f"    {echter_p2}: {p2_prob * 100:.1f}%")
    print(f"  Favorit:    {favorit}")
    print(f"  Konfidenz:  {konfidenz_label} {konfidenz_sterne}")

    if quoten_liste:
        analysiere_quoten(echter_p1, echter_p2, p1_prob, p2_prob, quoten_liste)

    return p1_prob, p2_prob


# ════════════════════════════════════════════════════════════
#  QUOTE EINGABE
# ════════════════════════════════════════════════════════════

def frage_quoten_ab(p1_name, p2_name) -> list:
    """
    Fragt bis zu 3 Buchmacher-Quoten ab.
    Gibt eine Liste von Dicts zurück: [{'name': ..., 'q1': ..., 'q2': ...}, ...]
    """
    print(f"\n  Quoten eingeben (Enter zum Überspringen):")
    print(f"  Format: Quote für {p1_name} und {p2_name}")

    buchmachers = ["Buch 1", "Buch 2", "Buch 3"]
    ergebnis    = []

    for i, buch_default in enumerate(buchmachers, 1):
        buch_name_in = input(f"  Buchmacher {i} Name (Enter = '{buch_default}'): ").strip()
        buch_name    = buch_name_in if buch_name_in else buch_default

        q1_text = input(f"    Quote {p1_name}: ").strip()
        if not q1_text:
            if i == 1:
                # Wenn erster Buch leer, direkt abbrechen
                break
            # Ab Buch 2: leere Eingabe = fertig
            break

        q2_text = input(f"    Quote {p2_name}: ").strip()
        if not q2_text:
            break

        try:
            q1 = float(q1_text.replace(",", "."))
            q2 = float(q2_text.replace(",", "."))
            if q1 <= 1.0 or q2 <= 1.0:
                print("    ⚠ Quoten müssen > 1.0 sein – ignoriert.")
                continue
            ergebnis.append({"name": buch_name, "q1": q1, "q2": q2})
        except ValueError:
            print("    ⚠ Ungültige Eingabe – ignoriert.")

    return ergebnis


# ════════════════════════════════════════════════════════════
#  CACHE
# ════════════════════════════════════════════════════════════

def pruefe_cache(ordner_pfad, cache_datei, zustand_datei=ZUSTAND_DATEI):
    if not os.path.exists(cache_datei) or not os.path.exists(zustand_datei):
        return False

    csv_dateien = glob.glob(os.path.join(ordner_pfad, "*.csv"))
    if not csv_dateien:
        return False

    cache_zeit = min(os.path.getmtime(cache_datei), os.path.getmtime(zustand_datei))
    for datei in csv_dateien:
        if os.path.getmtime(datei) > cache_zeit:
            return False

    try:
        with open(zustand_datei, "rb") as f:
            zustand = pickle.load(f)
        if zustand.get("code_hash", "") != berechne_code_hash():
            print("[CACHE] Code wurde verändert → berechne neu...")
            return False
    except Exception:
        return False

    return True


# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

def main():
    print("══════════════════════════════════════════════════════")
    print("  TENNIS MATCH PREDICTOR  v19")
    if LGB_VERFUEGBAR:
        print("  Ensemble: HGBC + LightGBM (auto-gewichtet) ✓")
    else:
        print("  Modell: HGBC  (LightGBM nicht installiert)")
    print("══════════════════════════════════════════════════════")

    # ── 1. Daten laden & Cache prüfen ─────────────────────
    cache_gueltig = pruefe_cache(DATEN_ORDNER, CACHE_DATEI)

    if cache_gueltig:
        try:
            print(f"\n[CACHE] Lade fertige Matrix aus '{CACHE_DATEI}'...")
            modell_daten = pd.read_pickle(CACHE_DATEI)
            zustand      = lade_zustand()

            if "spieler_info_historie" not in zustand:
                print("[CACHE] Alter Zustand → berechne neu...")
                cache_gueltig = False

        except Exception as e:
            print(f"[CACHE] Fehler beim Laden ({e}) → berechne neu...")
            cache_gueltig = False

    if not cache_gueltig:
        print("\n[CACHE] Berechne alles neu...")

        rohdaten = lade_lokale_daten(DATEN_ORDNER)
        if rohdaten is None:
            return

        (
            modell_daten,
            elo_g, elo_s,
            hist, h2h,
            spieler_namen, spieler_info_historie,
        ) = strukturiere_daten_fuer_modell(rohdaten)

        if modell_daten is None:
            return

        feature_spalten = list(modell_daten.drop("P1_Won", axis=1).columns)

        print(f"\n[CACHE] Speichere Matrix → '{CACHE_DATEI}'")
        modell_daten.to_pickle(CACHE_DATEI)

        speichere_zustand(
            elo_g, elo_s, hist, h2h,
            spieler_namen, spieler_info_historie, feature_spalten,
        )
        zustand = lade_zustand()

    # ── 2. Modell trainieren ──────────────────────────────
    tuning_input = input("\nOptuna-Hyperparameter-Tuning verwenden? (j/n, Standard: n): ").strip().lower()
    mit_tuning   = tuning_input in ["j", "ja", "y", "yes"]

    modell = trainiere_modell(modell_daten, mit_tuning=mit_tuning)
    speichere_modell(modell)

    # ── 3. Interaktive Vorhersage-Schleife ────────────────
    while True:
        print("\n════════════════════════════════════════════")
        print("Neues Match eingeben")
        print("════════════════════════════════════════════")

        p1_name = input("Spieler 1: ").strip()
        p2_name = input("Spieler 2: ").strip()

        surface       = input("Belag (Hard/Clay/Grass/Carpet): ").strip()
        tourney_level = input("Turnier-Level (G/M/500/250/C): ").strip()

        indoor_text = input("Indoor? (j/n): ").strip().lower()
        indoor      = 1 if indoor_text in ["j", "ja", "y", "yes", "1"] else 0

        datum_input     = input("Datum (YYYY-MM-DD, leer = heute): ").strip()
        aktuelles_datum = datum_input if datum_input else datetime.today()

        # Quoten abfragen (bis zu 3, alle optional)
        quoten_fragen = input("Buchmacher-Quoten eingeben? (j/n): ").strip().lower()
        quoten_liste  = []
        if quoten_fragen in ["j", "ja", "y", "yes"]:
            quoten_liste = frage_quoten_ab(p1_name, p2_name)

        try:
            vorhersage_einfach(
                p1_name=p1_name, p2_name=p2_name,
                surface=surface, tourney_level=tourney_level, indoor=indoor,
                aktuelles_datum=aktuelles_datum,
                quoten_liste=quoten_liste,
                zustand=zustand, modell=modell,
            )
        except Exception as e:
            print(f"\n❌ Fehler: {e}")

        nochmal = input("\nNoch ein Match? (j/n): ").strip().lower()
        if nochmal not in ["j", "ja", "y", "yes"]:
            print("\nProgramm beendet.")
            break


if __name__ == "__main__":
    main()