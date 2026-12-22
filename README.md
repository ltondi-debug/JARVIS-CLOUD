J.A.R.V.I.S. Cloud

Web app di intelligenza artificiale realizzata in Python con Flask e pensata per funzionare su PC, tablet e telefono.
Demo online: https://jarvis-cloud-0en9.onrender.com

Funzioni principali

• Risposte progressive: testo mostrato in tempo reale durante la generazione con supporto Markdown e blocchi di codice.
• Gestione conversazioni: elenco delle chat salvate nel browser con possibilità di creare, riaprire, rinominare ed eliminare ogni sessione.
• Scelta del modello: passaggio rapido tra modalità veloce e modalità avanzata.
• Modalità Tutor: interrogazioni guidate a 5 domande con valutazione finale basata sul materiale di studio.
• Appunti integrati: area dedicata nel browser per scrivere e conservare gli appunti senza modificare il codice.
• Allegati e creazione PDF: lettura di documenti PDF, analisi di foto caricate dal dispositivo, esportazione della chat e generazione di nuovi PDF su richiesta.
• Comandi vocali e ricerca web: input tramite microfono, lettura vocale delle risposte e strumenti Python per ricerche online e calcoli.
• Accesso protetto: blocco opzionale tramite variabile d'ambiente APP_PASSWORD.

Struttura del progetto

• app.py: server Flask, API streaming, estrazione PDF e strumenti Python.
• templates/index.html: interfaccia web responsiva e gestione dati nel browser.
• requirements.txt: pacchetti Python richiesti (flask, groq, gunicorn, pypdf, ddgs).
• appunti.txt: testo di base caricato quando il browser non ha appunti salvati.
• README.md: descrizione del progetto.

Avvio in locale

1. Scarica il progetto da GitHub ed entra nella cartella principale.
2. Installa le librerie con pip install -r requirements.txt.
3. Imposta GROQ_API_KEY (e opzionalmente APP_PASSWORD) nelle variabili d'ambiente.
4. Avvia il server con python app.py e apri http://127.0.0.1:5000.
