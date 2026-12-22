
J.A.R.V.I.S. Cloud — Assistente IA Web

Applicazione web basata su intelligenza artificiale sviluppata in Python (Flask) e collegata alle API di Groq, progettata per offrire un assistente personale di studio accessibile da browser, smartphone e iPad ovunque ci si trovi.
Demo Live: onrender.com
(Nota: ospitato su piano gratuito Render — dopo 15 minuti di inattività l'istanza va in sospensione e richiede circa 40–50 secondi per riavviarsi alla prima richiesta).

Funzionalità principali

• Streaming in tempo reale: risposte generate parola per parola con formattazione Markdown completa (grassetti, elenchi puntati e blocchi di codice tramite marked.js).
• Doppia modalità di intelligenza: selettore rapido nell'interfaccia per alternare tra il modello veloce (openai/gpt-oss-20b) e il modello avanzato per il ragionamento (openai/gpt-oss-120b).
• Gestione Appunti personale: pannello integrato "I miei Appunti" che salva il materiale di studio nella memoria locale del browser (localStorage), permettendo di aggiornare gli argomenti direttamente da iPad o telefono senza modificare il codice.
• Comandi rapidi per lo studio: pulsanti dedicati per interrogazioni, riassunti e creazione di quiz a risposta multipla basati sugli appunti caricati.
• Design responsivo: interfaccia ottimizzata sia per desktop che per dispositivi mobili/iPad (aggiungibile alla Schermata Home come Web App).

Struttura del repository

Mostra codice
Scarica SVG del diagramma

Tecnologie utilizzate

• Backend: Python 3, Flask, Gunicorn
• Intelligenza Artificiale: Groq Cloud API (openai/gpt-oss-20b, openai/gpt-oss-120b)
• Frontend: HTML5, CSS3, JavaScript (Fetch API Streams, localStorage, marked.js)
• Deploy & Versioning: GitHub, Render

Configurazione e Avvio in locale

1. Clona il repository:bash
git clone https://github.com
cd JARVIS-CLOUD
Usa il codice con cautela.
2. Installa le dipendenze:bash
pip install -r requirements.txt
Usa il codice con cautela.
3. Imposta la chiave API di Groq come variabile d'ambiente:bash
# Su Windows PowerShell
$env:GROQ_API_KEY="la_tua_chiave_groq"
Usa il codice con cautela.
4. Avvia il server:bash
python app.py
Usa il codice con cautela.
Apri il browser su http://127.0.0.1:5000.

Obiettivi del progetto

Progetto realizzato durante il primo anno di scuola superiore per approfondire lo sviluppo web full-stack con Python, l'integrazione di API REST in streaming, la gestione delle variabili d'ambiente in cloud e il deploy continuo tramite GitHub e Render.
