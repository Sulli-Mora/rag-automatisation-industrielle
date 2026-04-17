import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity

# ==================== CONFIG ====================
st.set_page_config(
    page_title="Assistant RAG Automatisation",
    page_icon="⚙️",
    layout="wide"
)

st.title("🤖 Assistant Diagnostic RAG – Automatisation Industrielle")
st.markdown("Pneumatique • Hydraulique • GRAFCET • Capteurs • Automates")

# ==================== BASE DE DONNÉES ====================
documents = [
    {"titre": "Vérin pneumatique", "contenu": "Le vérin ne sort pas : vérifier pression, distributeur, électrovanne."},
    {"titre": "Capteur", "contenu": "Capteur ne détecte pas : vérifier distance, alimentation 24V, câblage."},
    {"titre": "GRAFCET", "contenu": "Blocage étape : vérifier transitions, conditions logiques et capteurs."},
    {"titre": "Hydraulique", "contenu": "Faible pression : vérifier niveau huile, pompe, fuite éventuelle."},
    {"titre": "PLC", "contenu": "Sorties inactives : vérifier programme, alimentation 24V, relais."},
]

# ==================== CHARGEMENT MODELE ====================
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# ==================== EMBEDDINGS ====================
@st.cache_resource
def build_embeddings():
    texts = [d["titre"] + " : " + d["contenu"] for d in documents]
    emb = model.encode(texts)
    return texts, emb

texts, embeddings = build_embeddings()

# ==================== CHAT ====================
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ==================== RECHERCHE ====================
def search_rag(query):
    q_emb = model.encode([query])
    scores = cosine_similarity(q_emb, embeddings)[0]

    top_indices = np.argsort(scores)[-3:][::-1]
    return top_indices, scores

# ==================== GÉNÉRATION RÉPONSE ====================
def generate_response(prompt, top_indices, scores):
    context = []
    actions = []

    for i in top_indices:
        context.append(f"🔹 {texts[i]}")
        
        # Génération dynamique d'actions selon contenu
        if "pression" in texts[i]:
            actions.append("Vérifier pression du système")
        if "capteur" in texts[i].lower():
            actions.append("Tester capteur et alimentation 24V")
        if "automate" in texts[i].lower() or "plc" in texts[i].lower():
            actions.append("Contrôler programme automate")
        if "huile" in texts[i].lower():
            actions.append("Vérifier niveau d’huile hydraulique")

    # éviter doublons
    actions = list(set(actions))

    response = f"""
### 🔍 Diagnostic basé sur ta panne

{"\n".join(context)}

---

### 🧠 Analyse
La panne semble liée aux éléments ci-dessus. Le système a identifié les causes les plus probables en fonction de ta description.

---

### ✅ Actions recommandées
{"".join(["- " + a + "\n" for a in actions])}

⏱️ {datetime.now().strftime('%H:%M:%S')}
"""
    return response

# ==================== INPUT ====================
if prompt := st.chat_input("Décris ta panne..."):

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    top_indices, scores = search_rag(prompt)

    response = generate_response(prompt, top_indices, scores)

    st.session_state.messages.append({"role": "assistant", "content": response})

    with st.chat_message("assistant"):
        st.markdown(response)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.header("📚 Base de connaissances")

    for d in documents:
        st.write("•", d["titre"])

    st.info("RAG local actif (SentenceTransformer + Cosine Similarity)")