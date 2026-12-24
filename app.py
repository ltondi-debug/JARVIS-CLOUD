import os
import io
import json
import ast
import operator
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from groq import Groq
from pypdf import PdfReader
from ddgs import DDGS

from flask import send_from_directory
app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()

MODELLI_TESTO = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
MODELLO_VISIONE = "qwen/qwen3.8-27b"

CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
FILE_APPUNTI = os.path.join(CARTELLA_BASE, "appunti.txt")

def leggi_appunti_default():
    if os.path.exists(FILE_APPUNTI):
        with open(FILE_APPUNTI, "r", encoding="utf-8") as f:
            return f.read().strip()[:3000]
    return ""

def verifica_password(dati):
    if not APP_PASSWORD:
        return True
    pwd = (dati.get("password") or request.headers.get("X-App-Password") or "").strip()
    return pwd == APP_PASSWORD

# --- Strumenti Python reali (Tool Calling) ---
def cerca_sul_web(query):
    try:
        risultati = DDGS().text(query, region="it-it", max_results=4)
        if not risultati:
            return "Nessun risultato trovato sul web."
        testo = []
        for r in risultati:
            testo.append(f"- {r.get('title')}: {r.get('body')} ({r.get('href')})")
        return "\n".join(testo)
    except Exception as e:
        return f"Errore ricerca web: {str(e)}"

def calcola_espressione(espressione):
    operatori = {
        ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg
    }
    def valuta(nodo):
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
            return nodo.value
        elif isinstance(nodo, ast.BinOp) and type(nodo.op) in operatori:
            return operatori[type(nodo.op)](valuta(nodo.left), valuta(nodo.right))
        elif isinstance(nodo, ast.UnaryOp) and type(nodo.op) in operatori:
            return operatori[type(nodo.op)](valuta(nodo.operand))
        raise ValueError("Operazione non consentita")
    try:
        albero = ast.parse(espressione.replace("^", "**"), mode="eval")
        return str(round(valuta(albero.body), 6))
    except Exception as e:
        return f"Errore calcolo: {str(e)}"

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "cerca_sul_web",
            "description": "Cerca informazioni aggiornate su internet (notizie, meteo, eventi recenti, dati reali).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "La query di ricerca in italiano"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calcola_espressione",
            "description": "Esegue calcoli matematici esatti in Python.",
            "parameters": {
                "type": "object",
                "properties": {
                    "espressione": {"type": "string", "description": "Espressione matematica es. (125 * 4) / 2"}
                },
                "required": ["espressione"]
            }
        }
    }
]

@app.route("/")
def home():
    return render_template("index.html", richiede_password=bool(APP_PASSWORD))

@app.route("/ping", methods=["GET", "HEAD"])
def ping():
    return "ok", 200

@app.route("/verifica-accesso", methods=["POST"])
def verifica_accesso():
    dati = request.get_json(silent=True) or {}
    if verifica_password(dati):
        return jsonify({"ok": True})
    return jsonify({"ok": False, "errore": "Password errata"}), 401

@app.route("/estrai-pdf", methods=["POST"])
def estrai_pdf():
    if not verifica_password({}):
        return jsonify({"errore": "Non autorizzato"}), 401
    if "file" not in request.files:
        return jsonify({"errore": "Nessun file inviato"}), 400
    file = request.files["file"]
    try:
        reader = PdfReader(io.BytesIO(file.read()))
        testo = "\n".join(page.extract_text() or "" for page in reader.pages)
        return jsonify({"testo": testo.strip()[:8000], "nome": file.filename})
    except Exception as e:
        return jsonify({"errore": f"Impossibile leggere il PDF: {str(e)}"}), 400

@app.route("/chat", methods=["POST"])
def chat():
    dati = request.get_json(silent=True) or {}
    if not verifica_password(dati):
        return Response("Accesso negato: password non valida.", status=401)

    storico_browser = dati.get("cronologia", [])
    modello = dati.get("modello", "openai/gpt-oss-20b")
    appunti_browser = dati.get("appunti", "").strip()
    testo_pdf = dati.get("pdf_testo", "").strip()
    immagine_b64 = dati.get("immagine", "").strip()
    modalita_tutor = bool(dati.get("tutor", False))

    if not storico_browser:
        return Response("Nessun messaggio", status=400)

    if modello not in MODELLI_TESTO:
        modello = "openai/gpt-oss-20b"

    testo_appunti = appunti_browser[:4000] if appunti_browser else leggi_appunti_default()

    istruzioni = (
        "Sei J.A.R.V.I.S., l'assistente IA personale creato da uno studente del primo anno "
        "appassionato di informatica e motori. Rispondi in italiano in modo chiaro, "
        "ben strutturato e pratico.\n"
        "STRUMENTI: Hai accesso alla ricerca web ('cerca_sul_web') per dati attuali e alla calcolatrice ('calcola_espressione'). Usali quando servono.\n"
        "CREAZIONE PDF: Se l'utente ti chiede esplicitamente di creare o generare un PDF, racchiudi il contenuto del documento tra "
        "[CREA_PDF:Titolo_Documento] e [/CREA_PDF]. Fuori dai tag scrivi solo una breve conferma."
    )

    if modalita_tutor:
        istruzioni += (
            "\n\nMODALITA TUTOR INTERROGAZIONE ATTIVA: Comportati come un professore severo ma giusto. "
            "Fai UNA sola domanda alla volta basata sugli appunti o sul PDF dello studente. "
            "Quando risponde, valuta la risposta, correggi gli errori e passa alla domanda successiva (numera le domande da 1/5 a 5/5). "
            "Dopo la risposta alla domanda 5/5, emetti una pagella finale con VOTO IN DECIMI (es. Voto: 8/10) e consigli di ripasso."
        )

    if testo_appunti:
        istruzioni += f"\n\nAppunti dello studente:\n{testo_appunti}"
    if testo_pdf:
        istruzioni += f"\n\nContenuto del file PDF allegato:\n{testo_pdf[:6000]}"

    messaggi_invio = [{"role": "system", "content": istruzioni}]
    ultimi = storico_browser[-10:]

    for i, msg in enumerate(ultimi):
        if i == len(ultimi) - 1 and msg["role"] == "user" and immagine_b64:
            messaggi_invio.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": msg["content"]},
                    {"type": "image_url", "image_url": {"url": immagine_b64}}
                ]
            })
        else:
            messaggi_invio.append({"role": msg["role"], "content": msg["content"]})

    def genera():
        try:
            # Se c'e un'immagine usa il modello multimodale senza tool calling
            if immagine_b64:
                flusso = client.chat.completions.create(
                    model=MODELLO_VISIONE,
                    messages=messaggi_invio,
                    stream=True,
                    max_tokens=1200
                )
                for chunk in flusso:
                    yield chunk.choices[0].delta.content or ""
                return

            # Passaggio 1: verifica se l'IA vuole usare un Tool Python (Web Search o Calcolatrice)
            prima_risposta = client.chat.completions.create(
                model=modello,
                messages=messaggi_invio,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                max_tokens=1200
            )
            msg_ai = prima_risposta.choices[0].message

            if msg_ai.tool_calls:
                messaggi_invio.append(msg_ai)
                for tool_call in msg_ai.tool_calls:
                    nome_fn = tool_call.function.name
                    args = json.loads(tool_call.function.arguments or "{}")
                    if nome_fn == "cerca_sul_web":
                        yield "*[Ricerca sul web in corso...]*\n\n"
                        risultato = cerca_sul_web(args.get("query", ""))
                    elif nome_fn == "calcola_espressione":
                        risultato = calcola_espressione(args.get("espressione", ""))
                    else:
                        risultato = "Strumento non disponibile."

                    messaggi_invio.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": nome_fn,
                        "content": risultato
                    })

                # Passaggio 2: risposta finale in streaming dopo aver ottenuto i dati dal tool
                flusso_finale = client.chat.completions.create(
                    model=modello,
                    messages=messaggi_invio,
                    stream=True,
                    max_tokens=1200
                )
                for chunk in flusso_finale:
                    yield chunk.choices[0].delta.content or ""
            else:
                yield msg_ai.content or ""

        except Exception as e:
            yield f"Errore API: {str(e)}"

    return Response(stream_with_context(genera()), mimetype="text/plain")


@app.route("/manifest.json")
def pwa_manifest():
    return send_from_directory(app.static_folder, "manifest.json", mimetype="application/manifest+json")

@app.route("/sw.js")
def pwa_sw():
    resp = send_from_directory(app.static_folder, "sw.js", mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    return resp

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
