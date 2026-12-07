"""Application de démonstration — Système intelligent de dépistage (agent médecin de tri DQN).

Lancer avec :  streamlit run app.py
Fichiers nécessaires dans le même dossier (créés par le notebook du membre 6) :
    agent_dqn.keras, patients_simulation.csv, comparaison.csv
"""
import time
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Dépistage intelligent", layout="wide")

# ---------------------------------------------------------------------------
# Paramètres (les mêmes que dans le notebook du membre 6)
# ---------------------------------------------------------------------------
SERVICES = ['cardio', 'hepato', 'diabeto', 'nephro', 'dermato']
NOMS_SERVICES = {'cardio': 'Cardiologie', 'hepato': 'Hépatologie', 'diabeto': 'Diabétologie',
                 'nephro': 'Néphrologie', 'dermato': 'Dermatologie'}
PATIENTS_PAR_JOUR = 20
PLACES = [2, 2, 2, 1, 1]
ATTENTE_MAX = 5
ATTENDRE, RENVOYER = 5, 6
NOMS_ACTIONS = ['Convoquer en cardio', 'Convoquer en hépato', 'Convoquer en diabéto',
                'Convoquer en néphro', 'Convoquer en dermato', 'Attendre', 'Renvoyer']
RECOMPENSES = {'malade_convoque': 10, 'sain_convoque': -3, 'mauvais_service': -10,
               'malade_renvoye': -10, 'sain_renvoye': 1, 'malade_attend': -1, 'sans_place': -1}


@st.cache_resource
def charger_agent():
    return keras.models.load_model('agent_dqn.keras', compile=False)


@st.cache_data
def charger_donnees():
    return pd.read_csv('patients_simulation.csv'), pd.read_csv('comparaison.csv', index_col=0)


model = charger_agent()
patients, comparaison = charger_donnees()

# Patients rangés par motif : chaque jour, les 5 motifs arrivent avec la même fréquence
PAR_MOTIF = [np.where(patients['motif'].values == m)[0] for m in range(5)]

def tirer_patients(rng, n):
    return [int(rng.choice(PAR_MOTIF[rng.integers(0, 5)])) for _ in range(n)]


# ---------------------------------------------------------------------------
# L'agent et l'environnement (même logique que le notebook)
# ---------------------------------------------------------------------------
def masque(etat):
    return np.concatenate([etat[7:12] > 0, [True, True]])


def q_values(etat):
    return model(etat[None, :], training=False).numpy()[0]


def decision_dqn(etat):
    q = q_values(etat)
    q[~masque(etat)] = -np.inf
    return int(np.argmax(q))


def construire_etat(p, places, attente):
    motif = [0] * 5
    motif[int(p['motif'])] = 1
    places_norm = [places[j] / PLACES[j] for j in range(5)]
    return np.array([p['risque_global'], p['risque']] + motif + places_norm + [attente / ATTENTE_MAX], dtype=np.float32)


def resultat_action(action, p, places):
    """Applique l'action et renvoie (récompense, texte du résultat)."""
    malade = p['vrai_label'] == 1
    if action < 5 and places[action] > 0:
        places[action] -= 1
        if action == p['motif']:
            if malade:
                return RECOMPENSES['malade_convoque'], 'Malade trouvé'
            return RECOMPENSES['sain_convoque'], 'Place utilisée pour un patient sain'
        return RECOMPENSES['mauvais_service'], 'Mauvais spécialiste'
    if action == RENVOYER:
        if malade:
            return RECOMPENSES['malade_renvoye'], 'Malade renvoyé chez lui'
        return RECOMPENSES['sain_renvoye'], 'Patient sain renvoyé (bonne décision)'
    r = RECOMPENSES['malade_attend'] if malade else 0
    if action < 5:
        r += RECOMPENSES['sans_place']
    return r, 'Attend jusqu\'à demain'


def politique_regle(p, places):
    if p['risque'] > 0.5:
        return int(p['motif']) if places[int(p['motif'])] > 0 else ATTENDRE
    return RENVOYER


def politique_fifo(p, places):
    return int(p['motif']) if places[int(p['motif'])] > 0 else ATTENDRE


def simuler_journee(graine, strategie):
    rng = np.random.default_rng(graine)
    file = [dict(patients.iloc[i]) for i in tirer_patients(rng, PATIENTS_PAR_JOUR)]
    if strategie != 'Premier arrivé':
        file.sort(key=lambda q: -q['risque'])
    places = list(PLACES)
    lignes = []
    for ordre, p in enumerate(file, start=1):
        places_avant = places[int(p['motif'])]
        etat = construire_etat(p, places, 0)
        if strategie == 'Agent DQN':
            action = decision_dqn(etat)
        elif strategie == 'Règle fixe':
            action = politique_regle(p, places)
        else:
            action = politique_fifo(p, places)
        reward, texte = resultat_action(action, p, places)
        lignes.append({
            'Ordre': ordre,
            'Motif': NOMS_SERVICES[p['service']],
            'Risque global': round(p['risque_global'], 2),
            'Risque spécialiste': round(p['risque'], 2),
            'Places libres (motif)': places_avant,
            'Décision': NOMS_ACTIONS[action],
            'Vraiment malade ?': 'oui' if p['vrai_label'] == 1 else 'non',
            'Résultat': texte,
            'Récompense': reward
        })
    return pd.DataFrame(lignes), places



# ---------------------------------------------------------------------------
# Simulation du cabinet médical (page animée)
# ---------------------------------------------------------------------------
CSS_CABINET = """
<style>
.cab {display:grid; gap:10px; margin-bottom:10px;}
.cab3 {grid-template-columns: 1.3fr 1fr 1fr;}
.cab5 {grid-template-columns: repeat(5, 1fr);}
.cab2 {grid-template-columns: 1fr 1fr;}
.salle {border:1px solid #c9ced6; border-radius:10px; padding:10px; min-height:95px; background:#fafbfc;}
.salle h4 {margin:0 0 6px 0; font-size:15px;}
.salle .sous {font-size:12px; color:#666; margin-bottom:6px;}
.actif {border:2px solid #2b6cb0; background:#eef5ff;}
.chip {display:inline-block; padding:2px 7px; margin:2px; border-radius:12px; font-size:12px; color:#fff;}
.faible {background:#38a169;} .moyen {background:#dd8a1f;} .eleve {background:#d0392b;}
.fiche {font-size:13px; line-height:1.5;}
.ok {color:#2f855a; font-weight:600;} .ko {color:#c53030; font-weight:600;}
</style>
"""


def classe_risque(r):
    return 'faible' if r < 0.3 else ('moyen' if r < 0.7 else 'eleve')


def chip(p, extra=''):
    return f"<span class='chip {classe_risque(p['risque'])}'>P{p['num']}{extra}</span>"


def texte_patient(p):
    age = 'âge inconnu' if pd.isnull(p.get('age')) else f"{int(p['age'])} ans"
    sexe = p.get('sexe')
    sexe = 'sexe inconnu' if pd.isnull(sexe) else ('homme' if sexe == 1 else 'femme')
    return f"P{p['num']} · {age} · {sexe}"


def init_cabinet(graine):
    st.session_state.cab = {
        'rng': np.random.default_rng(graine), 'jour': 0, 'numero': 0, 'file': [], 'salle_attente': [],
        'places': list(PLACES), 'vus': {s: [] for s in SERVICES}, 'maison': [], 'journal': [],
        'stats': {'malades_trouves': 0, 'malades_renvoyes': 0, 'places_gaspillees': 0, 'consultations': 0}
    }


def nouveau_jour(cab):
    for p in cab['salle_attente']:
        p['attente'] += 1
    cab['jour'] += 1
    arrivees = []
    for i in tirer_patients(cab['rng'], PATIENTS_PAR_JOUR):
        cab['numero'] += 1
        p = dict(patients.iloc[i])
        p['attente'] = 0
        p['num'] = cab['numero']
        arrivees.append(p)
    cab['file'] = sorted(cab['salle_attente'] + arrivees, key=lambda q: -q['risque'])
    cab['salle_attente'] = []
    cab['places'] = list(PLACES)
    cab['vus'] = {s: [] for s in SERVICES}
    cab['maison'] = []


def decider(cab):
    p = cab['file'][0]
    etat = construire_etat(p, cab['places'], p['attente'])
    return p, decision_dqn(etat)


def appliquer(cab, p, action):
    cab['file'].pop(0)
    reward, texte = resultat_action(action, p, cab['places'])
    st_ = cab['stats']
    if texte in ('Malade trouvé', 'Place utilisée pour un patient sain', 'Mauvais spécialiste'):
        st_['consultations'] += 1
        signe = {'Malade trouvé': ' ✓', 'Place utilisée pour un patient sain': ' ✗', 'Mauvais spécialiste': ' ?'}[texte]
        cab['vus'][SERVICES[action]].append(chip(p, signe))
        if texte == 'Malade trouvé':
            st_['malades_trouves'] += 1
        elif texte == 'Place utilisée pour un patient sain':
            st_['places_gaspillees'] += 1
        else:
            cab['salle_attente'].append(p)          # mauvais service : il revient demain
    elif action == RENVOYER:
        cab['maison'].append(chip(p, ' !' if p['vrai_label'] == 1 else ''))
        if p['vrai_label'] == 1:
            st_['malades_renvoyes'] += 1
    elif p['attente'] >= ATTENTE_MAX:               # trop attendu : il abandonne
        texte = 'Abandon après 5 jours d\'attente'
        cab['maison'].append(chip(p, ' !' if p['vrai_label'] == 1 else ''))
        if p['vrai_label'] == 1:
            st_['malades_renvoyes'] += 1
    else:
        cab['salle_attente'].append(p)
    cab['journal'].append({'Jour': cab['jour'], 'Patient': f"P{p['num']}", 'Motif': NOMS_SERVICES[p['service']],
                           'Risque global': round(p['risque_global'], 2), 'Risque spécialiste': round(p['risque'], 2),
                           'Décision du médecin de tri': NOMS_ACTIONS[action], 'Résultat': texte})


def dessiner_cabinet(cab, courant=None, action=None, etape=0):
    file = cab['file'][1:] if (courant is not None and etape > 0) else cab['file']
    accueil = ''.join(chip(p) for p in file) or "<span class='sous'>personne</span>"
    gen, tri = "<span class='sous'>libre</span>", "<span class='sous'>en attente d'un patient</span>"
    if courant is not None and etape >= 1:
        gen = (f"<div class='fiche'><b>{texte_patient(courant)}</b><br>Motif : {NOMS_SERVICES[courant['service']]}"
               f"<br>Risque global : <b>{courant['risque_global']:.2f}</b></div>")
    if courant is not None and etape >= 2:
        tri = (f"<div class='fiche'><b>P{courant['num']}</b> · analyses → risque {courant['service']} : "
               f"<b>{courant['risque']:.2f}</b><br>Décision : <b>{NOMS_ACTIONS[action]}</b></div>")
    html = CSS_CABINET + "<div class='cab cab3'>"
    html += f"<div class='salle'><h4>Accueil — file du jour ({len(file)})</h4><div class='sous'>triée du risque le plus élevé au plus faible</div>{accueil}</div>"
    html += f"<div class='salle {'actif' if etape == 1 else ''}'><h4>Médecin généraliste</h4><div class='sous'>questionnaire → modèle généraliste</div>{gen}</div>"
    html += f"<div class='salle {'actif' if etape == 2 else ''}'><h4>Médecin de tri (agent DQN)</h4><div class='sous'>convoquer, attendre ou renvoyer</div>{tri}</div>"
    html += "</div><div class='cab cab5'>"
    for j, s in enumerate(SERVICES):
        libres = cab['places'][j]
        html += (f"<div class='salle'><h4>{NOMS_SERVICES[s]}</h4><div class='sous'>places libres : {libres} / {PLACES[j]}</div>"
                 f"{''.join(cab['vus'][s])}</div>")
    html += "</div><div class='cab cab2'>"
    attente = ''.join(chip(p, f" ({p['attente']} j)") for p in cab['salle_attente']) or "<span class='sous'>personne</span>"
    maison = ''.join(cab['maison']) or "<span class='sous'>personne</span>"
    html += f"<div class='salle'><h4>Salle d'attente — revus demain ({len(cab['salle_attente'])})</h4>{attente}</div>"
    html += f"<div class='salle'><h4>Retour à la maison ({len(cab['maison'])})</h4><div class='sous'>! = il était malade</div>{maison}</div>"
    html += "</div>"
    return html

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
st.sidebar.title("Dépistage intelligent")
page = st.sidebar.radio("Page", ["Le projet", "Cabinet médical", "Un patient", "Une journée à l'hôpital", "Comparaison"])
st.sidebar.caption("Agent médecin de tri entraîné par DQN — basé sur l'Article 1 (Mahajan et al., 2024)")

if page == "Le projet":
    st.title("Système intelligent de dépistage")
    st.markdown("""
**Objectif métier :** détecter plus de malades à temps avec les mêmes ressources.

1. Un **modèle généraliste** estime le risque global du patient à partir d'un questionnaire simple (âge, sexe, motif).
2. **Cinq modèles spécialistes** (cœur, foie, diabète, rein, peau) estiment le risque de chaque maladie.
3. Un **agent DQN** joue le rôle d'un **médecin de tri** : il décide quel patient est prioritaire, vers quel
   spécialiste l'envoyer, ou s'il peut attendre, avec un nombre de places limité.
4. Le **spécialiste** confirme ensuite le diagnostic.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Patients par jour", PATIENTS_PAR_JOUR)
    c2.metric("Places de consultation par jour", sum(PLACES))
    c3.metric("Patients de test dans la simulation", len(patients))

elif page == "Cabinet médical":
    st.title("Cabinet médical : la simulation en direct")
    st.write("Chaque patient passe par l'accueil, le médecin généraliste, le médecin de tri (agent DQN), "
             "puis chez le spécialiste, en salle d'attente ou à la maison. "
             "Couleur du patient = risque du spécialiste : vert < 0,3, orange < 0,7, rouge ≥ 0,7. "
             "Chez le spécialiste : ✓ malade confirmé, ✗ pas malade, ? mauvais service.")
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1.2])
    graine = c4.number_input("Graine (change les patients)", 0, 9999, 3)
    vitesse = c4.slider("Vitesse de l'animation (secondes)", 0.2, 2.0, 0.8)
    if 'cab' not in st.session_state:
        init_cabinet(int(graine))
        nouveau_jour(st.session_state.cab)

    def recommencer():
        init_cabinet(int(graine))
        nouveau_jour(st.session_state.cab)

    def finir_journee():
        cab_ = st.session_state.cab
        while cab_['file']:
            p_, a_ = decider(cab_)
            appliquer(cab_, p_, a_)

    def demander_animation():
        st.session_state.animer = True

    cab = st.session_state.cab
    c1.button("Recommencer", on_click=recommencer)
    c2.button("Patient suivant", on_click=demander_animation, disabled=len(cab['file']) == 0)
    c2.button("Finir la journée", on_click=finir_journee, disabled=len(cab['file']) == 0)
    c3.button("Jour suivant", on_click=lambda: nouveau_jour(st.session_state.cab), disabled=len(cab['file']) > 0)
    zone = st.empty()
    if st.session_state.pop('animer', False) and cab['file']:
        p, action = decider(cab)
        for etape in (1, 2):
            zone.markdown(dessiner_cabinet(cab, p, action, etape), unsafe_allow_html=True)
            time.sleep(vitesse)
        appliquer(cab, p, action)
        st.rerun()
    zone.markdown(dessiner_cabinet(cab), unsafe_allow_html=True)
    stats = cab['stats']
    k = st.columns(5)
    k[0].metric("Jour", cab['jour'])
    k[1].metric("Malades trouvés", stats['malades_trouves'])
    k[2].metric("Malades renvoyés", stats['malades_renvoyes'])
    k[3].metric("Places gaspillées", stats['places_gaspillees'])
    k[4].metric("Malades pour 100 consultations",
                round(100 * stats['malades_trouves'] / stats['consultations'], 1) if stats['consultations'] else 0)
    if cab['journal']:
        st.subheader("Journal des décisions")
        st.dataframe(pd.DataFrame(cab['journal'][::-1]), hide_index=True, width='stretch')

elif page == "Un patient":
    st.title("Un patient : que décide le médecin de tri ?")
    col_g, col_d = st.columns([1, 2])
    with col_g:
        service = st.selectbox("Motif de consultation", SERVICES, format_func=lambda s: NOMS_SERVICES[s])
        liste = patients[patients['service'] == service].reset_index(drop=True)
        numero = st.selectbox("Patient", liste.index, format_func=lambda i: f"Patient n°{liste.loc[i, 'id_patient']}")
        p = liste.loc[numero]
        places_service = st.slider("Places libres dans ce service aujourd'hui", 0, PLACES[int(p['motif'])], PLACES[int(p['motif'])])
        attente = st.slider("Jours d'attente du patient", 0, ATTENTE_MAX, 0)
    places = list(PLACES)
    places[int(p['motif'])] = places_service
    etat = construire_etat(p, places, attente)
    action = decision_dqn(etat)
    with col_d:
        m1, m2 = st.columns(2)
        m1.metric("Risque global (généraliste)", f"{p['risque_global']:.2f}")
        m2.metric("Risque du spécialiste", f"{p['risque']:.2f}")
        st.subheader(f"Décision de l'agent : {NOMS_ACTIONS[action]}")
        q = q_values(etat)
        possibles = masque(etat)
        tableau_q = pd.DataFrame({'Action': NOMS_ACTIONS, 'Q-value': np.round(q, 3),
                                  'Possible ?': ['oui' if ok else 'non (plus de place)' for ok in possibles]})
        st.caption("Q-values du réseau DQN : l'agent choisit l'action possible qui a la plus grande Q-value.")
        st.dataframe(tableau_q, hide_index=True, width='stretch')
        with st.expander("Diagnostic confirmé par le spécialiste"):
            st.write("Malade" if p['vrai_label'] == 1 else "Pas malade")

elif page == "Une journée à l'hôpital":
    st.title("Une journée à l'hôpital")
    st.write(f"{PATIENTS_PAR_JOUR} patients arrivent, mais il n'y a que {sum(PLACES)} places : "
             "cardio 2, hépato 2, diabéto 2, néphro 1, dermato 1.")
    c1, c2 = st.columns(2)
    graine = c1.number_input("Numéro de la journée (change les patients)", 0, 9999, 1)
    strategie = c2.radio("Stratégie", ["Agent DQN", "Règle fixe", "Premier arrivé"], horizontal=True, key='strategie')
    journee, places_fin = simuler_journee(int(graine), strategie)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Malades trouvés", int((journee['Résultat'] == 'Malade trouvé').sum()))
    k2.metric("Malades renvoyés", int((journee['Résultat'] == 'Malade renvoyé chez lui').sum()))
    k3.metric("Places gaspillées", int((journee['Résultat'] == 'Place utilisée pour un patient sain').sum()))
    k4.metric("Récompense totale", int(journee['Récompense'].sum()))
    st.dataframe(journee, hide_index=True, width='stretch')
    st.caption("Ordre : la file est regardée du risque le plus élevé au plus faible "
               "(sauf « Premier arrivé », qui suit l'ordre d'arrivée).")

else:
    st.title("Comparaison des trois stratégies")
    st.write("Moyennes sur 20 périodes simulées de 10 jours, avec les mêmes patients pour les trois stratégies "
             "(résultats du notebook du membre 6).")
    st.dataframe(comparaison, width='stretch')
    colonnes = ['Malades trouvés pour 100 consultations', '% des malades détectés', 'Malades renvoyés']
    cols = st.columns(3)
    for col, nom in zip(cols, colonnes):
        col.subheader(nom)
        col.bar_chart(comparaison[nom])
