import os
import io
from flask import Flask, render_template, request, Response, stream_with_context
from groq import Groq
from pypdf import PdfReader

app = Flask(__name__)
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

MODELLI_TESTO = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
MODELLO_VISIONE = "qwen/qwen3.8-27b"

CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
FILE_APPUNTI = os.path.join(CARTELLA_BASE, "appunti.txt")

def leggi_appunti_default():
    if os.path.exists(FILE_APPUNTI):
        with open(FILE_APPUNTI, "r", encoding="utf-8") as f:
            return f.read().strip()[:3000]
    return ""

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ping", methods=["GET", "HEAD"])
def ping():
    return "ok", 200

@app.route("/estrai-pdf", methods=["POST"])
def estrai_pdf():
    if "file" not in request.files:
        return {"errore": "Nessun file inviato"}, 400
    file = request.files["file"]
    try:
        reader = PdfReader(io.BytesIO(file.read()))
        testo = "\n".join(page.extract_text() or "" for page in reader.pages)
        return {"testo": testo.strip()[:8000], "nome": file.filename}
    except Exception as e:
        return {"errore": f"Impossibile leggere il PDF: {str(e)}"}, 400

@app.route("/chat", methods=["POST"])
def chat():
    dati = request.get_json(silent=True) or {}
    storico_browser = dati.get("cronologia", [])
    modello = dati.get("modello", "openai/gpt-oss-20b")
    appunti_browser = dati.get("appunti", "").strip()
    testo_pdf = dati.get("pdf_testo", "").strip()
    immagine_b64 = dati.get("immagine", "").strip()

    if not storico_browser:
        return Response("Nessun messaggio", status=400)

    if modello not in MODELLI_TESTO:
        modello = "openai/gpt-oss-20b"

    testo_appunti = appunti_browser[:4000] if appunti_browser else leggi_appunti_default()

    istruzioni = (
        "Sei J.A.R.V.I.S., l'assistente IA personale creato da uno studente del primo anno "
        "appassionato di informatica e motori. Rispondi in italiano in modo chiaro, "
        "ben strutturato e pratico.\n"
        "CAPACITA CREAZIONE PDF: Se l'utente ti chiede esplicitamente di creare, generare o preparare un file PDF "
        "(es. 'fammi un pdf', 'crea un pdf con...'), racchiudi il contenuto esatto del documento tra i tag "
        "[CREA_PDF:Titolo_Documento] e [/CREA_PDF]. Fuori dai tag scrivi solo una breve conferma."
    )
    if testo_appunti:
        istruzioni += f"\n\nAppunti dello studente:\n{testo_appunti}"
    if testo_pdf:
        istruzioni += f"\n\nContenuto del file PDF allegato dallo studente:\n{testo_pdf[:6000]}"

    messaggi_invio = [{"role": "system", "content": istruzioni}]

    # Prende gli ultimi 8 messaggi inviati dal browser (architettura stateless multi-utente)
    ultimi = storico_browser[-8:]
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

    modello_finale = MODELLO_VISIONE if immagine_b64 else modello

    def genera():
        try:
            flusso = client.chat.completions.create(
                model=modello_finale,
                messages=messaggi_invio,
                stream=True,
                max_tokens=1200
            )
            for chunk in flusso:
                testo = chunk.choices[0].delta.content or ""
                yield testo
        except Exception as e:
            yield f"Errore API: {str(e)}"

    return Response(stream_with_context(genera()), mimetype="text/plain")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
