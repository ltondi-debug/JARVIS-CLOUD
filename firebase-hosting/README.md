# Pagine Privacy e Termini su Firebase (gratis, senza dominio)

Questa cartella pubblica le stesse pagine Privacy e Termini di JARVIS CLOUD
sul dominio Firebase gia autorizzato in Google Cloud Console:
jarvis-cloud-a0921.firebaseapp.com

Serve perche Google non accetta onrender.com come dominio autorizzato
(e un dominio pubblico condiviso, non privato). Sul dominio Firebase
gia presente in "Domini autorizzati 1" l'avviso "Dominio mancante" sparisce.

## Passo unico per un adulto (una sola volta)

Sul computer, con Node.js installato:

1. Apri un terminale nella cartella JARVIS-CLOUD/firebase-hosting
2. Lancia questi due comandi:

   npx firebase-tools@latest login
   npx firebase-tools@latest deploy --only hosting --project jarvis-cloud-a0921

   Al primo comando si apre il browser: accedi con l'account Google
   proprietario del progetto Firebase jarvis-cloud-a0921 e dai il consenso.
   Non scrivere mai password o codici in chat.

## Dopo la pubblicazione

In Google Cloud Console (OAuth > Schermata di consenso) imposta:

- Privacy policy URL: https://jarvis-cloud-a0921.firebaseapp.com/privacy
- Terms of service URL: https://jarvis-cloud-a0921.firebaseapp.com/termini

Poi premi "Publish app" / porta lo stato a "In production".

Le pagine su Render (jarvis-cloud-0en9.onrender.com/privacy e /termini)
restano attive e invariate: questa cartella le copia soltanto sul dominio
Firebase, non tocca l'app Flask su Render.
