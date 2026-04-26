import streamlit as st
import pandas as pd
from datetime import datetime

import main


st.set_page_config(
    page_title="Tennis Modell",
    page_icon="🎾",
    layout="centered"
)


@st.cache_resource
def lade_modell_und_zustand():
    modell = main.lade_modell()
    zustand = main.lade_zustand()
    return modell, zustand


def berechne_quoten(p1_name, p2_name, p1_prob, p2_prob, quoten_liste):
    if not quoten_liste:
        return None

    faire_p1_liste = []
    faire_p2_liste = []
    zeilen = []

    for buch in quoten_liste:
        q1 = buch["q1"]
        q2 = buch["q2"]

        imp1 = 1 / q1
        imp2 = 1 / q2
        overround = imp1 + imp2

        fair_p1 = imp1 / overround
        fair_p2 = imp2 / overround
        marge = (overround - 1) * 100

        faire_p1_liste.append(fair_p1)
        faire_p2_liste.append(fair_p2)

        zeilen.append({
            "Buchmacher": buch["name"],
            f"Quote {p1_name}": q1,
            f"Quote {p2_name}": q2,
            f"Fair {p1_name} %": round(fair_p1 * 100, 2),
            f"Fair {p2_name} %": round(fair_p2 * 100, 2),
            "Marge %": round(marge, 2),
        })

    consensus_p1 = sum(faire_p1_liste) / len(faire_p1_liste)
    consensus_p2 = sum(faire_p2_liste) / len(faire_p2_liste)

    return {
        "tabelle": pd.DataFrame(zeilen),
        "consensus_p1": consensus_p1,
        "consensus_p2": consensus_p2,
        "faire_quote_p1": 1 / consensus_p1,
        "faire_quote_p2": 1 / consensus_p2,
        "edge_p1": (p1_prob - consensus_p1) * 100,
        "edge_p2": (p2_prob - consensus_p2) * 100,
    }


st.title("🎾 Tennis Vorhersage-Modell")

try:
    modell, zustand = lade_modell_und_zustand()
    st.success("Modell wurde geladen.")
except Exception as e:
    st.error(f"Modell oder Zustand konnte nicht geladen werden: {e}")
    st.stop()


st.subheader("Match eingeben")

spieler_liste = sorted(set(zustand["spieler_namen"].values()))

p1_name = st.selectbox(
    "Spieler 1",
    options=spieler_liste,
    index=None,
    placeholder="Spieler 1 suchen..."
)

p2_name = st.selectbox(
    "Spieler 2",
    options=spieler_liste,
    index=None,
    placeholder="Spieler 2 suchen..."
)

surface = st.selectbox("Belag", ["Hard", "Clay", "Grass", "Carpet"])
tourney_level = st.selectbox("Turnier-Level", ["G", "M", "500", "250", "C"])
indoor = st.checkbox("Indoor?")

datum = st.date_input("Datum", value=datetime.today())


st.subheader("Buchmacher-Quoten")

quoten_liste = []

for i in range(1, 4):
    with st.expander(f"Buchmacher {i}", expanded=(i == 1)):
        name = st.text_input(f"Name Buchmacher {i}", value=f"Buchmacher {i}", key=f"name_{i}")
        q1 = st.number_input(f"Quote {p1_name or 'Spieler 1'}", min_value=1.01, value=1.80, step=0.01, key=f"q1_{i}")
        q2 = st.number_input(f"Quote {p2_name or 'Spieler 2'}", min_value=1.01, value=2.00, step=0.01, key=f"q2_{i}")
        aktiv = st.checkbox(f"Diesen Buchmacher verwenden", value=(i == 1), key=f"aktiv_{i}")

        if aktiv:
            quoten_liste.append({
                "name": name,
                "q1": q1,
                "q2": q2
            })


if st.button("Vorhersage berechnen"):
    if not p1_name or not p2_name:
        st.warning("Bitte beide Spielernamen eingeben.")
        st.stop()

    try:
        p1_id = main.finde_id_von_name(p1_name, zustand["spieler_namen"])
        p2_id = main.finde_id_von_name(p2_name, zustand["spieler_namen"])

        p1_info = main.hole_letzte_spieler_info(p1_id, zustand, datum)
        p2_info = main.hole_letzte_spieler_info(p2_id, zustand, datum)

        echter_p1 = zustand["spieler_namen"].get(p1_id, p1_name)
        echter_p2 = zustand["spieler_namen"].get(p2_id, p2_name)

        p1_prob, p2_prob = main.vorhersage_match(
            p1_id=p1_id,
            p2_id=p2_id,
            surface=surface,
            tourney_level=tourney_level,
            indoor=1 if indoor else 0,
            zustand=zustand,
            modell=modell,
            p1_hand=p1_info["hand"],
            p2_hand=p2_info["hand"],
            p1_rank_points=p1_info["rank_points"],
            p2_rank_points=p2_info["rank_points"],
            p1_rank=p1_info["rank"],
            p2_rank=p2_info["rank"],
            p1_age=p1_info["age"],
            p2_age=p2_info["age"],
            p1_ht=p1_info["ht"],
            p2_ht=p2_info["ht"],
            aktuelles_datum=datum,
        )

        st.subheader("Modell-Ergebnis")

        col1, col2 = st.columns(2)
        st.subheader("📊 Modell-Wahrscheinlichkeiten")

        st.write(f"**{echter_p1}**")
        st.progress(p1_prob)
        st.write(f"{p1_prob * 100:.1f}%")

        st.write(f"**{echter_p2}**")
        st.progress(p2_prob)
        st.write(f"{p2_prob * 100:.1f}%")

        if p1_prob > p2_prob:
            st.success(f"🏆 Favorit: {echter_p1}")
        else:
            st.success(f"🏆 Favorit: {echter_p2}")

        favorit = echter_p1 if p1_prob >= p2_prob else echter_p2
        st.info(f"Favorit laut Modell: **{favorit}**")

        analyse = berechne_quoten(echter_p1, echter_p2, p1_prob, p2_prob, quoten_liste)

        if analyse:
            st.subheader("Quoten-Analyse")
            st.dataframe(analyse["tabelle"], use_container_width=True)

            st.write("### Faire Consensus-Quote")
            col3, col4 = st.columns(2)
            col3.metric(echter_p1, f"{analyse['faire_quote_p1']:.2f}")
            col4.metric(echter_p2, f"{analyse['faire_quote_p2']:.2f}")

            st.write("### Edge")
            col5, col6 = st.columns(2)


            def zeige_edge(name, edge):
                if edge > 0:
                    st.success(f"{name}: +{edge:.2f}%")
                else:
                    st.error(f"{name}: {edge:.2f}%")


            st.subheader("💰 Edge")

            col5, col6 = st.columns(2)

            with col5:
                zeige_edge(echter_p1, analyse["edge_p1"])

            with col6:
                zeige_edge(echter_p2, analyse["edge_p2"])

    except Exception as e:
        st.error(f"Fehler: {e}")