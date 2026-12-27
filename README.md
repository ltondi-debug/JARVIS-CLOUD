J.A.R.V.I.S. Cloud

🇮🇹 Italiano | 🇬🇧 English

Italiano

Web app di intelligenza artificiale realizzata in Python con Flask e pensata per funzionare su PC, tablet e telefono.
Sito attivo: https://jarvis-cloud-0en9.onrender.com

Funzioni principali

• Risposte progressive: testo mostrato in tempo reale durante la generazione con supporto Markdown e blocchi di codice.
• Gestione conversazioni: elenco delle chat salvate nel browser con possibilità di creare, riaprire, rinominare ed eliminare ogni sessione.
• Scelta del modello: passaggio rapido tra modalità veloce e modalità avanzata.
• Modalità Tutor: interrogazioni guidate a 5 domande con valutazione finale basata sul materiale di studio.
• Appunti integrati: area dedicata nel browser per scrivere e conservare gli appunti senza modificare il codice.
• Allegati e creazione PDF: lettura di documenti PDF, analisi di foto caricate dal dispositivo, esportazione della chat e generazione di nuovi PDF su richiesta.
• Comandi vocali e ricerca web: input tramite microfono, lettura vocale delle risposte e strumenti Python per ricerche online e calcoli.
• Accesso protetto: blocco opzionale tramite variabile d'ambiente APP_PASSWORD.
• Upload appunti: carica un PDF o la foto di una pagina e JARVIS crea sintesi, flashcard e quiz da quel materiale (pulsante «Carica appunti» nella barra laterale).
• Modalità ripasso: flashcard con ripetizione scaglionata (non la sai → tra 10 minuti; la sai bene → tra qualche giorno) e interrogazione a voce con valutazione in chat.
• Briefing da maggiordomo: pulsante «Briefing del mattino» (o scrivi «briefing») con meteo della tua città, promemoria di oggi e prossimi, ricordi importanti e flashcard da ripassare; ascoltabile a voce.
• Memoria vera: comandi in chat «ricorda che la verifica di storia è venerdì», «ricordami tra 20 minuti di...», «cosa ricordi di me» e «dimentica ...»; pagina «Cosa ricordo di te» modificabile con ricordi, promemoria, flashcard e città del meteo. I dati si salvano nel browser e, dopo l'accesso, si sincronizzano con Firebase. L’API di stato richiede un token Firebase valido e separa i dati per account; il disco di Render può essere temporaneo.
• Meteo gratuito: il briefing usa Open-Meteo (nessuna chiave API). Imposta la città in «Cosa ricordo di te» oppure con la variabile METEO_CITTA su Render.

Struttura del progetto

• app.py: server Flask, API streaming, estrazione PDF e strumenti Python.
• templates/index.html: interfaccia web responsiva e gestione dati nel browser.
• requirements.txt: pacchetti Python richiesti (flask, groq, gunicorn, pypdf, ddgs).
• appunti.txt: testo di base caricato quando il browser non ha appunti salvati.
• README.md: documentazione bilingue del progetto.

Avvio in locale

1. Scarica il progetto da GitHub ed entra nella cartella principale.
2. Installa le librerie con pip install -r requirements.txt.
3. Imposta GROQ_API_KEY (e opzionalmente APP_PASSWORD) nelle variabili d'ambiente.
4. Avvia il server con python app.py e apri http://127.0.0.1:5000.


English

AI-powered web application built with Python and Flask, designed to work seamlessly across desktop, tablet, and mobile devices.
Live Web App: https://jarvis-cloud-0en9.onrender.com

Key Features

• Real-time Streaming: responses displayed word-by-word with full Markdown and code block formatting.
• Conversation Manager: browser-saved chat history with options to create, reopen, rename, and delete individual sessions.
• Model Selector: quick toggle between fast mode and advanced reasoning mode.
• Tutor Mode: guided 5-question quizzes with a final grade based on your study material.
• Built-in Notes: dedicated browser storage area to write and keep study notes without editing the source code.
• Attachments & PDF Generation: PDF text extraction, image analysis from device uploads, full chat PDF export, and on-demand PDF document creation.
• Voice Controls & Web Search: microphone speech-to-text input, text-to-speech playback, and Python tools for live web search and math calculations.
• Password Protection: optional access lock via the APP_PASSWORD environment variable.
• Notes Upload: upload a PDF or a photo of a page and JARVIS builds a summary, flashcards and a quiz from it ("Carica appunti" button in the sidebar).
• Review Mode: flashcards with spaced repetition (don't know it → in 10 minutes; know it well → in a few days) plus voice quizzing graded in chat.
• Butler Briefing: "Briefing del mattino" button (or type "briefing") with weather for your city, today's reminders and upcoming ones, important memories and due flashcards; listenable by voice.
• Real Memory: chat commands "ricorda che...", "ricordami tra 20 minuti di...", "cosa ricordi di me" and "dimentica ..."; an editable "Cosa ricordo di te" page with memories, reminders, flashcards and weather city. Data is stored in the browser and synced with Firebase after sign-in. The state API requires a valid Firebase token and isolates each account; Render disk may be temporary.
• Free Weather: the briefing uses Open-Meteo (no API key). Set the city in "Cosa ricordo di te" or with the METEO_CITTA variable on Render.

Project Structure

• app.py: Flask backend, streaming API, PDF parser, and Python tools.
• templates/index.html: responsive web interface and client-side state management.
• requirements.txt: required Python dependencies (flask, groq, gunicorn, pypdf, ddgs).
• appunti.txt: fallback study notes loaded when browser storage is empty.
• README.md: bilingual project documentation.

Local Setup

1. Clone or download the repository and open the root folder.
2. Install dependencies with pip install -r requirements.txt.
3. Set GROQ_API_KEY (and optionally APP_PASSWORD) as environment variables.
4. Run python app.py and open http://127.0.0.1:5000 in your browser.
