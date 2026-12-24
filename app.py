import os
import io
import json
import ast
import operator
import base64
from datetime import datetime, timezone
from flask import Flask, render_template, request, Response, stream_with_context, jsonify, send_from_directory
from groq import Groq
from pypdf import PdfReader
from ddgs import DDGS

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()

MODELLI_TESTO = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
MODELLO_VISIONE = "qwen/qwen3.8-27b"

CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
FILE_APPUNTI = os.path.join(CARTELLA_BASE, "appunti.txt")
FILE_STATO = os.environ.get("JARVIS_STATE_FILE") or os.path.join(CARTELLA_BASE, "jarvis_state.json")


def leggi_appunti_default():
    if os.path.exists(FILE_APPUNTI):
        with open(FILE_APPUNTI, "r", encoding="utf-8") as f:
            return f.read().strip()[:3000]
    return ""


def _estrai_password_richiesta(dati=None):
    dati = dati or {}
    if isinstance(dati, dict) and dati.get("password"):
        return str(dati.get("password")).strip()
    if request.form and request.form.get("password"):
        return str(request.form.get("password")).strip()
    return (request.headers.get("X-App-Password") or "").strip()


def verifica_password(dati=None):
    if not APP_PASSWORD:
        return True
    return _estrai_password_richiesta(dati) == APP_PASSWORD


def _carica_stato_disco():
    if os.path.exists(FILE_STATO):
        try:
            with open(FILE_STATO, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {
        "profile": {"name": "Lorenzo", "role": "Studente & tecnico", "email": ""},
        "notes": [],
        "history": [],
        "updatedAt": None,
    }


def _salva_stato_disco(payload):
    cartella = os.path.dirname(os.path.abspath(FILE_STATO))
    if cartella:
        os.makedirs(cartella, exist_ok=True)
    tmp_path = FILE_STATO + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, FILE_STATO)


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
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }

    def valuta(nodo):
        if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
            return nodo.value
        if isinstance(nodo, ast.BinOp) and type(nodo.op) in operatori:
            return operatori[type(nodo.op)](valuta(nodo.left), valuta(nodo.right))
        if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in operatori:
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
                "required": ["query"],
            },
        },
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
                "required": ["espressione"],
            },
        },
    },
]


def _firebase_config_from_env():
    raw = (os.environ.get("FIREBASE_CONFIG_JSON") or "").strip()
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("apiKey"):
                return parsed
        except Exception:
            pass
    cfg = {
        "apiKey": os.environ.get("FIREBASE_API_KEY", "").strip(),
        "authDomain": os.environ.get("FIREBASE_AUTH_DOMAIN", "").strip(),
        "projectId": os.environ.get("FIREBASE_PROJECT_ID", "").strip(),
        "storageBucket": os.environ.get("FIREBASE_STORAGE_BUCKET", "").strip(),
        "messagingSenderId": os.environ.get("FIREBASE_MESSAGING_SENDER_ID", "").strip(),
        "appId": os.environ.get("FIREBASE_APP_ID", "").strip(),
    }
    return cfg if cfg["apiKey"] else None


@app.route("/")
def home():
    return render_template(
        "index.html",
        richiede_password=bool(APP_PASSWORD),
        firebase_config=_firebase_config_from_env(),
    )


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


@app.route("/api/state", methods=["GET", "POST"])
def api_state():
    if request.method == "GET":
        if not verifica_password({}):
            return jsonify({"errore": "Non autorizzato"}), 401
        stato = _carica_stato_disco()
        return jsonify(stato)

    dati = request.get_json(silent=True) or {}
    if not verifica_password(dati):
        return jsonify({"errore": "Non autorizzato"}), 401

    attuale = _carica_stato_disco()
    if isinstance(dati.get("profile"), dict):
        attuale["profile"] = {**attuale.get("profile", {}), **dati["profile"]}
    if isinstance(dati.get("notes"), list):
        attuale["notes"] = [str(n) for n in dati["notes"][:200]]
    if isinstance(dati.get("history"), list):
        attuale["history"] = dati["history"][-100:]
    attuale["updatedAt"] = dati.get("updatedAt") or datetime.now(timezone.utc).isoformat()

    _salva_stato_disco(attuale)
    return jsonify({"ok": True, "updatedAt": attuale["updatedAt"]})


@app.route("/chat", methods=["POST"])
def chat():
    is_multipart = bool(request.files) or (request.content_type or "").startswith("multipart/form-data")
    dati = {} if is_multipart else (request.get_json(silent=True) or {})

    if not verifica_password(dati):
        return Response("Accesso negato: password non valida.", status=401)

    if is_multipart:
        messaggio = (request.form.get("message") or "").strip()
        system_custom = (request.form.get("system") or "").strip()
        modello = (request.form.get("modello") or "openai/gpt-oss-20b").strip()
        appunti_browser = (request.form.get("appunti") or "").strip()
        testo_pdf = (request.form.get("pdf_testo") or "").strip()
        modalita_tutor = (request.form.get("tutor") or "").lower() in {"1", "true", "yes"}
        immagine_b64 = (request.form.get("immagine") or "").strip()

        raw_history = request.form.get("history") or "[]"
        try:
            parsed_hist = json.loads(raw_history)
        except Exception:
            parsed_hist = []

        storico_browser = []
        if isinstance(parsed_hist, list):
            for item in parsed_hist:
                if isinstance(item, dict) and item.get("text") is not None:
                    storico_browser.append({"role": item.get("role", "user"), "content": str(item.get("text"))})

        pdf_estratti = []
        for f in request.files.getlist("files"):
            nome = (f.filename or "").lower()
            mime = (f.mimetype or "").lower()
            raw_bytes = f.read()
            if not raw_bytes:
                continue
            if mime.startswith("image/") and not immagine_b64:
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                immagine_b64 = f"data:{mime or 'image/jpeg'};base64,{b64}"
            elif nome.endswith(".pdf") or mime == "application/pdf":
                try:
                    reader = PdfReader(io.BytesIO(raw_bytes))
                    estratto = "\n".join(p.extract_text() or "" for p in reader.pages).strip()
                    if estratto:
                        pdf_estratti.append(f"[{f.filename}]\n{estratto[:4000]}")
                except Exception:
                    pass
            elif nome.endswith((".txt", ".md", ".py", ".json", ".html", ".csv", ".log")):
                try:
                    txt = raw_bytes.decode("utf-8", errors="replace")[:3000]
                    pdf_estratti.append(f"[{f.filename}]\n{txt}")
                except Exception:
                    pass

        if pdf_estratti:
            extra_docs = "\n\n".join(pdf_estratti)
            testo_pdf = f"{testo_pdf}\n\n{extra_docs}".strip() if testo_pdf else extra_docs

        if messaggio:
            storico_browser.append({"role": "user", "content": messaggio})
    else:
        storico_browser = dati.get("cronologia", [])
        modello = dati.get("modello", "openai/gpt-oss-20b")
        appunti_browser = (dati.get("appunti") or "").strip()
        testo_pdf = (dati.get("pdf_testo") or "").strip()
        immagine_b64 = (dati.get("immagine") or "").strip()
        modalita_tutor = bool(dati.get("tutor", False))
        system_custom = (dati.get("system") or "").strip()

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
    if system_custom:
        istruzioni += f"\n\nPreferenza aggiuntiva utente: {system_custom[:800]}"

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
        ruolo = msg.get("role", "user")
        contenuto = msg.get("content", "")
        if i == len(ultimi) - 1 and ruolo == "user" and immagine_b64:
            messaggi_invio.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": contenuto},
                    {"type": "image_url", "image_url": {"url": immagine_b64}},
                ],
            })
        else:
            messaggi_invio.append({"role": ruolo, "content": contenuto})

    def genera():
        try:
            if immagine_b64:
                flusso = client.chat.completions.create(
                    model=MODELLO_VISIONE,
                    messages=messaggi_invio,
                    stream=True,
                    max_tokens=1200,
                )
                for chunk in flusso:
                    yield chunk.choices[0].delta.content or ""
                return

            prima_risposta = client.chat.completions.create(
                model=modello,
                messages=messaggi_invio,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                max_tokens=1200,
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
                        "content": risultato,
                    })

                flusso_finale = client.chat.completions.create(
                    model=modello,
                    messages=messaggi_invio,
                    stream=True,
                    max_tokens=1200,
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
