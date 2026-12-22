import os
from flask import Flask, render_template, request, Response, stream_with_context, jsonify
from groq import Groq

app = Flask(__name__)

# Legge la chiave API dalle variabili d'ambiente di Render
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODELLO = "openai/gpt-oss-20b"

CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
FILE_APPUNTI = os.path.join(CARTELLA_BASE, "appunti.txt")

def crea_sistema():
    istruzioni = (
        "Sei J.A.R.V.I.S., l'assistente IA personale creato da uno studente del primo anno "
        "appassionato di informatica e motori. Rispondi in italiano in modo chiaro, "
        "diretto e pratico."
    )
    if os.path.exists(FILE_APPUNTI):
        with open(FILE_APPUNTI, "r", encoding="utf-8") as f:
            testo = f.read().strip()[:3000]
            if testo:
                istruzioni += f"\n\nAppunti dello studente:\n{testo}"
    return {"role": "system", "content": istruzioni}

cronologia = [crea_sistema()]

@app.route("/")
def home():
    return render_template("index.html", modello="Cloud Groq • Llama 3.1")

@app.route("/chat", methods=["POST"])
def chat():
    domanda = (request.get_json(silent=True) or {}).get("messaggio", "").strip()
    if not domanda:
        return Response("Messaggio vuoto", status=400)

    cronologia.append({"role": "user", "content": domanda})
    contesto = [cronologia[0]] + cronologia[-8:]

    def genera():
        risposta_completa = ""
        try:
            flusso = client.chat.completions.create(
                model=MODELLO,
                messages=contesto,
                stream=True,
                max_tokens=600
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
    cronologia = [crea_sistema()]
    return jsonify({"stato": "ok"})

@app.route("/salva", methods=["POST"])
def salva():
    return jsonify({"file": "Funzione attiva solo nella versione locale su PC"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
