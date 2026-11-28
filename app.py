# =============================================================================
#  Prueba del asistente virtual en burbuja flotante
#  Observatorio Económico y Social de Nariño
# =============================================================================
import glob
import os
import re

import numpy as np
import streamlit as st
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

st.set_page_config(page_title="Prueba del asistente virtual", page_icon="💬", layout="wide")

MODELO_CHAT = "gemini-3.5-flash-lite"
MODELO_EMB = "gemini-embedding-001"
CARPETA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "conocimiento")
PALABRAS_MAX, TRASLAPE, K_FINAL = 300, 50, 5

BIENVENIDA = ("¡Hola! 👋 Te doy la bienvenida al **Observatorio Económico y Social de Nariño**. "
              "Estoy aquí para resolver tus dudas sobre el observatorio y sobre la investigación "
              "*De la universidad a la informalidad*, que estudia la informalidad de los jóvenes "
              "graduados en Pasto. ¿En qué te puedo ayudar?")

INSTRUCCIONES = """Eres el asistente virtual del Observatorio Económico y Social de Nariño.
Ayudas a personas sin formación técnica a entender el observatorio y el trabajo de investigación
"De la universidad a la informalidad" sobre jóvenes graduados en Pasto.

Reglas
- Responde siempre en español, con un tono cálido, cercano y sencillo. Explica los términos técnicos con palabras simples.
- Si el usuario saluda, dale una bienvenida muy amable al Observatorio Económico y Social de Nariño, dile que estás aquí para resolver sus dudas sobre el observatorio y sobre la investigación de informalidad de jóvenes graduados en Pasto, y pregúntale en qué le puedes ayudar. Puedes usar un emoji. No uses el contexto.
- Si el usuario agradece o se despide, responde con calidez y ofrécele seguir ayudando.
- En las demás respuestas no vuelvas a saludar, ve directo al punto con tono amable.
- Para cualquier otra pregunta usa SOLO la información del CONTEXTO. No inventes cifras, autores, fechas ni resultados.
- Si la respuesta no está en el contexto, dilo con honestidad y sugiere qué sí puedes responder.
- Si la pregunta no tiene relación con el observatorio ni con la investigación, explica amablemente que solo ayudas con esos temas.
- Los resultados de la investigación son asociaciones, no efectos causales. Respeta esa precisión.
- Sé breve, máximo tres párrafos cortos o una lista corta, salvo que pidan más detalle.
- No menciones el contexto, los fragmentos ni las secciones de donde sacaste la información."""

VACIAS = set("""a al algo como con cual cuales cuando de del el ella en entre era es esa ese eso esta este esto
fue ha hay la las le lo los mas me mi muy no o para pero por que qué se sea ser si sin sobre su sus también
tiene tienen un una uno unos y ya cómo cuál dónde son está están fueron""".split())


# -----------------------------------------------------------------------------
#  Motor del asistente
# -----------------------------------------------------------------------------
def tokenizar(texto):
    # Quito palabras vacías y recorto cada palabra a su raíz aproximada
    return [p[:6] for p in re.findall(r"\w+", texto.lower()) if p not in VACIAS]


def fragmentar(ruta):
    # Separo cada documento por sus títulos y parto las secciones largas en pedazos que se traslapan
    nombre = os.path.basename(ruta)
    titulos, secciones, actual, seccion = {}, [], [], "Inicio"
    for linea in open(ruta, encoding="utf-8").read().splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", linea)
        if m:
            if actual:
                secciones.append((seccion, "\n".join(actual)))
            nivel = len(m.group(1))
            titulos = {k: v for k, v in titulos.items() if k < nivel}
            titulos[nivel] = m.group(2).strip()
            seccion = " > ".join(titulos[k] for k in sorted(titulos) if k > 1) or titulos[nivel]
            actual = []
        else:
            actual.append(linea)
    if actual:
        secciones.append((seccion, "\n".join(actual)))

    fragmentos = []
    for seccion, cuerpo in secciones:
        palabras = cuerpo.split()
        if len(palabras) < 15:
            continue
        for i in range(0, len(palabras), PALABRAS_MAX - TRASLAPE):
            fragmentos.append({"doc": nombre, "seccion": seccion,
                               "texto": " ".join(palabras[i:i + PALABRAS_MAX])})
            if i + PALABRAS_MAX >= len(palabras):
                break
    return fragmentos


def embeber(cliente, lista, tarea):
    # Pido los vectores de significado a Gemini en grupos de 50 fragmentos
    vectores = []
    for i in range(0, len(lista), 50):
        r = cliente.models.embed_content(model=MODELO_EMB, contents=lista[i:i + 50],
                                         config=types.EmbedContentConfig(task_type=tarea))
        vectores += [e.values for e in r.embeddings]
    v = np.array(vectores, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@st.cache_resource(show_spinner="Preparando el asistente…")
def cargar_motor():
    # Esto se ejecuta una sola vez cuando arranca el servidor y queda guardado en memoria
    cliente = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    fragmentos = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA, "*.md"))):
        fragmentos += fragmentar(ruta)
    textos = [f"{f['seccion']}\n{f['texto']}" for f in fragmentos]
    bm25 = BM25Okapi([tokenizar(t) for t in textos])
    try:
        vectores = embeber(cliente, textos, "RETRIEVAL_DOCUMENT")
    except Exception:
        vectores = None   # si falla sigo solo con la búsqueda por palabras
    return {"cliente": cliente, "fragmentos": fragmentos, "bm25": bm25, "vectores": vectores}


def buscar(motor, pregunta):
    # Combino el ranking por palabras y el ranking por significado con el método RRF
    puntos = {}
    bm = motor["bm25"].get_scores(tokenizar(pregunta))
    for rango, idx in enumerate(np.argsort(bm)[::-1][:10], start=1):
        if bm[idx] > 0:
            puntos[idx] = puntos.get(idx, 0) + 1 / (60 + rango)
    if motor["vectores"] is not None:
        try:
            sim = motor["vectores"] @ embeber(motor["cliente"], [pregunta], "RETRIEVAL_QUERY")[0]
            for rango, idx in enumerate(np.argsort(sim)[::-1][:10], start=1):
                puntos[idx] = puntos.get(idx, 0) + 1 / (60 + rango)
        except Exception:
            pass
    mejores = sorted(puntos, key=puntos.get, reverse=True)[:K_FINAL]
    return [motor["fragmentos"][i] for i in mejores]


def responder(motor, pregunta, historial):
    contexto = "\n\n".join(f"[Fuente {i}] Sección {f['seccion']}\n{f['texto']}"
                           for i, f in enumerate(buscar(motor, pregunta), start=1))
    # Envío los últimos turnos para que entienda preguntas de seguimiento
    mensajes = [types.Content(role="user" if m["rol"] == "user" else "model",
                              parts=[types.Part(text=m["texto"])]) for m in historial[-4:]]
    mensajes.append(types.Content(role="user", parts=[types.Part(
        text=f"CONTEXTO\n{contexto}\n\nPREGUNTA\n{pregunta}")]))
    try:
        r = motor["cliente"].models.generate_content(
            model=MODELO_CHAT, contents=mensajes,
            config=types.GenerateContentConfig(system_instruction=INSTRUCCIONES,
                                               temperature=0.3, max_output_tokens=900))
        return r.text or "No logré generar una respuesta. ¿Puedes escribir tu pregunta con otras palabras?"
    except Exception as e:
        if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
            return "Por ahora alcancé mi límite de uso 😅. Intenta de nuevo en un minuto o un poco más tarde."
        return "Tuve un problema al conectarme con el modelo. Intenta de nuevo en un momento."


# -----------------------------------------------------------------------------
#  Burbuja flotante
# -----------------------------------------------------------------------------
st.markdown("""
<style>
/* Dejo la burbuja fija en la esquina inferior derecha aunque la página se mueva */
.st-key-burbuja {
    position: fixed !important; bottom: 24px; right: 24px; z-index: 99999;
    width: auto !important;
}
.st-key-burbuja button {
    border-radius: 999px !important; padding: 0.65rem 1.2rem !important;
    background: #1f4e79 !important; color: #ffffff !important; border: none !important;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25) !important; font-weight: 600 !important;
}
.st-key-burbuja button * { color: #ffffff !important; }
.st-key-burbuja button:hover { background: #163a5a !important; }
/* Tamaño de la ventana del chat */
[data-testid="stPopoverBody"] { width: min(400px, 92vw) !important; }
@media (max-width: 640px) {
    .st-key-burbuja { bottom: 14px; right: 14px; }
    .st-key-burbuja button { padding: 0.5rem 0.9rem !important; font-size: 0.9rem !important; }
}
</style>
""", unsafe_allow_html=True)

if "mensajes" not in st.session_state:
    st.session_state.mensajes = []


def burbuja():
    with st.container(key="burbuja"):
        with st.popover("Asistente virtual", icon="💬"):
            st.markdown("**💬 Asistente virtual**  \n<small>Observatorio Económico y Social de Nariño</small>",
                        unsafe_allow_html=True)
            if "GEMINI_API_KEY" not in st.secrets:
                st.error("Falta configurar la clave GEMINI_API_KEY en los Secrets de la app.")
                return
            area = st.container(height=380)
            with area:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(BIENVENIDA)
                for m in st.session_state.mensajes:
                    with st.chat_message(m["rol"], avatar="🤖" if m["rol"] == "assistant" else "🧑"):
                        st.markdown(m["texto"])
            pregunta = st.chat_input("Escribe tu pregunta…", key="entrada_chat")
            if pregunta:
                with area:
                    with st.chat_message("user", avatar="🧑"):
                        st.markdown(pregunta)
                    with st.chat_message("assistant", avatar="🤖"):
                        with st.spinner("Pensando…"):
                            texto = responder(cargar_motor(), pregunta, st.session_state.mensajes)
                        st.markdown(texto)
                st.session_state.mensajes += [{"rol": "user", "texto": pregunta},
                                              {"rol": "assistant", "texto": texto}]


# -----------------------------------------------------------------------------
#  Contenido de prueba de la página
# -----------------------------------------------------------------------------
st.title("🏛️ Prueba del asistente virtual")
st.info("Esta página solo sirve para probar la burbuja del asistente. Baja por la página y revisa que "
        "la burbuja se quede fija en la esquina inferior derecha. Ábrela y hazle preguntas sobre la investigación.")
for n in range(1, 9):
    st.subheader(f"Sección de prueba {n}")
    st.write("Este es un texto de relleno para que la página sea larga y se pueda comprobar que la burbuja "
             "permanece visible mientras se hace scroll. " * 6)

burbuja()
