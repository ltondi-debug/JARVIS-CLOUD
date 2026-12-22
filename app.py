import os
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from groq import Groq

app = Flask(__name__)

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

MODELLI_CONSENTITI = {
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b"
}

CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
FILE_APPUNTI = os.path.join(CARTELLA_BASE, "appunti.txt")

def leggi_appunti_default():
    if os.path.exists(FILE_APPUNTI):
        with open(FILE_APPUNTI, "r", encoding="utf-8") as f:
            return f.read().strip()[:3000]
    return ""

cronologia = []

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ping", methods=["GET", "HEAD"])
def ping():
    return "ok", 200

@app.route("/chat", methods=["POST"])
def chat():
    dati = request.get_json(silent=True) or {}
    domanda = dati.get("messaggio", "").strip()
    modello = dati.get("modello", "openai/gpt-oss-20b")
    appunti_browser = dati.get("appunti", "").strip()

    if not domanda:
        return Response("Messaggio vuoto", status=400)

    if modello not in MODELLI_CONSENTITI:
        modello = "openai/gpt-oss-20b"

    testo_appunti = appunti_browser[:4000] if appunti_browser else leggi_appunti_default()

    istruzioni = (
        "Sei J.A.R.V.I.S., l'assistente IA personale creato da uno studente del primo anno "
        "appassionato di informatica e motori. Rispondi in italiano in modo chiaro, "
        "ben strutturato (usa elenchi puntati, grassetto e blocchi di codice quando utili) e pratico."
    )
    if testo_appunti:
        istruzioni += f"\n\nAppunti dello studente su cui basarti:\n{testo_appunti}"

    cronologia.append({"role": "user", "content": domanda})
    messaggi_invio = [{"role": "system", "content": istruzioni}] + cronologia[-8:]

    def genera():
        risposta_completa = ""
        try:
            flusso = client.chat.completions.create(
                model=modello,
                messages=messaggi_invio,
                stream=True,
                max_tokens=1000
            )
            for chunk in flusso:
                testo = chunk.choices[0].delta.content or ""
                risposta_completa += testo
                yield testo
            cronologia.append({"role": "assistant", "content": risposta_completa})
        except Exception as e:
            yield f"Errore API: {str(e)}"

    return Response(stream_with_context(genera()), mimetype="text/plain")

@app.route("/reset", methods=["POST"])
def reset():
    global cronologia
    cronologia = []
    return jsonify({"stato": "ok"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
