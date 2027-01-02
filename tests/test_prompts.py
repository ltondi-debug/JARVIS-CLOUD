import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


def risposta(testo):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=testo, tool_calls=None), finish_reason='stop'
    )])


class PromptTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._reset_limiti_ip()

    def test_chat_conserva_modello_e_istruzioni(self):
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Che cosa è un buco nero?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': 'Appunti di prova'
            })
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.get_data(as_text=True), 'Risposta di prova')
            args = crea.call_args.kwargs
            self.assertEqual(args['model'], 'openai/gpt-oss-20b')
            system = args['messages'][0]['content']
            for elemento in ('aspirapolvere', 'fonti', 'risultati web', 'promemoria', 'tabelle Markdown', 'Appunti di prova'):
                self.assertIn(elemento, system)
            # Senza livello scelto il predefinito e "superiori".
            self.assertIn('LIVELLO SUPERIORI', system)

    def test_livello_superiori_e_medie(self):
        casi = {
            'superiori': ('LIVELLO SUPERIORI', 'termini tecnici'),
            'medie': ('LIVELLO MEDIE', 'scuola media'),
            'valore-strano': ('LIVELLO SUPERIORI', 'termini tecnici'),
        }
        for livello, attesi in casi.items():
            with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
                res = self.client.post('/chat', json={
                    'cronologia': [{'role': 'user', 'content': 'Spiegami come funziona un alternatore'}],
                    'modello': 'openai/gpt-oss-20b', 'appunti': '', 'livello': livello
                })
                self.assertEqual(res.status_code, 200)
                system = crea.call_args.kwargs['messages'][0]['content']
                for elemento in attesi:
                    self.assertIn(elemento, system)
                if livello == 'medie':
                    self.assertNotIn('LIVELLO SUPERIORI', system)

    def test_istruzioni_speciali_per_domanda(self):
        casi = [
            ("Mi è comparso un errore 0xDEADBEEF, cosa significa?",
             ('TRADUTTORE ERRORI PC', 'UNO ALLA VOLTA')),
            ("Aiutami con un esercizio in Python: somma due numeri",
             ('AIUTO CODICE', 'riga per riga')),
            ("Fammi un piano di studio per la verifica di storia del 10/01/2027",
             ('PIANO STUDIO PER UNA VERIFICA', 'giorno per giorno')),
        ]
        for domanda, attesi in casi:
            with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
                res = self.client.post('/chat', json={
                    'cronologia': [{'role': 'user', 'content': domanda}],
                    'modello': 'openai/gpt-oss-20b', 'appunti': '', 'livello': 'superiori'
                })
                self.assertEqual(res.status_code, 200)
                system = crea.call_args.kwargs['messages'][0]['content']
                for elemento in attesi:
                    self.assertIn(elemento, system)

    def test_domanda_generica_non_ha_istruzione_speciale(self):
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Che cosa è un buco nero?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
            self.assertEqual(res.status_code, 200)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertNotIn('TRADUTTORE ERRORI PC', system)
            self.assertNotIn('AIUTO CODICE', system)
            self.assertNotIn('PIANO STUDIO PER UNA VERIFICA', system)

    def test_jarvis_e_un_ia_generale_non_solo_informatica_e_moto(self):
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Perché il cielo è azzurro?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
            self.assertEqual(res.status_code, 200)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('assistente IA personale generale', system)
            self.assertIn('qualsiasi domanda legittima', system)
            self.assertIn('senza limitarti a informatica e motori', system)
            self.assertNotIn('appassionato di informatica e motori. Rispondi', system)

    def test_saluto_solo_prima_risposta_e_corretto_per_orario(self):
        from datetime import datetime
        self.assertEqual(jarvis._saluto_orario(datetime.fromisoformat('2026-12-29T09:00:00')), 'Buongiorno')
        self.assertEqual(jarvis._saluto_orario(datetime.fromisoformat('2026-12-29T15:00:00')), 'Buon pomeriggio')
        self.assertEqual(jarvis._saluto_orario(datetime.fromisoformat('2026-12-29T21:00:00')), 'Buonasera')
        # Prima risposta: il saluto sbagliato viene corretto con l'orario vero.
        pulito = jarvis._pulisci_saluti('Buongiorno signore. Ecco la risposta.\n\nBuona serata!', True)
        self.assertTrue(pulito.startswith(jarvis._saluto_orario() + '.'))
        self.assertNotIn('Buona serata', pulito)
        # Dalla seconda risposta: saluto iniziale e finale rimossi.
        pulito2 = jarvis._pulisci_saluti('Buongiorno. Ecco la risposta.\n\nBuonasera', False)
        self.assertTrue(pulito2.startswith('Ecco la risposta'))
        self.assertNotIn('Buonasera', pulito2)
        # Il prompt della seconda risposta vieta esplicitamente il saluto.
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [
                    {'role': 'user', 'content': 'Ciao'},
                    {'role': 'assistant', 'content': 'Buongiorno. Come posso aiutare?'},
                    {'role': 'user', 'content': 'Spiegami i numeri primi'},
                ],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
            self.assertEqual(res.status_code, 200)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('questa non e la prima risposta', system)
            self.assertIn('Non iniziare con buongiorno', system)

    def test_presentazione_rapida_senza_modello(self):
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Fai un introduzione di te'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
            self.assertEqual(res.status_code, 200)
            crea.assert_not_called()
            testo = res.get_data(as_text=True)
            self.assertIn('Sono J.A.R.V.I.S.', testo)
            self.assertTrue(testo.startswith(jarvis._saluto_orario() + ', signore.'))

    def test_lingua_inglese_prompt_saluto_e_presentazione(self):
        from datetime import datetime
        self.assertEqual(jarvis._lingua_scelta('en-US'), 'en')
        self.assertEqual(jarvis._lingua_scelta('xx'), 'it')
        self.assertEqual(jarvis._lingua_scelta(''), 'it')
        self.assertEqual(jarvis._saluto_orario(datetime.fromisoformat('2026-12-29T21:00:00'), 'en'), 'Good evening')
        self.assertEqual(jarvis._saluto_orario(datetime.fromisoformat('2026-12-29T09:00:00'), 'xx'), 'Buongiorno')
        self.assertIn('inglese (English)', jarvis._istruzione_lingua('en'))
        self.assertIn('italiano (Italian)', jarvis._istruzione_lingua('xx'))
        # Prompt chat in inglese: il system prompt chiede la lingua scelta.
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'What is a browser?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': '', 'lingua': 'en'
            })
            self.assertEqual(res.status_code, 200)
            res.get_data(as_text=True)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('inglese (English)', system)
            self.assertIn('Rispondi interamente in questa lingua', system)
        # Presentazione in inglese: risposta rapida senza chiamare il modello.
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Who are you?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': '', 'lingua': 'en'
            })
            self.assertEqual(res.status_code, 200)
            crea.assert_not_called()
            testo = res.get_data(as_text=True)
            self.assertIn('I am J.A.R.V.I.S.', testo)
            saluto_en = jarvis._saluto_orario(lingua='en')
            self.assertTrue(testo.startswith(saluto_en + '.'))
        # Lingua non valida: ricade su italiano.
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Che cosa è un browser?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': '', 'lingua': 'xx'
            })
            self.assertEqual(res.status_code, 200)
            res.get_data(as_text=True)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('italiano (Italian)', system)

    def test_lingue_studio_e_guide(self):
        for lingua in ('en', 'es', 'fr', 'de', 'pt'):
            with self.subTest(lingua=lingua):
                # Le guide statiche italiane non devono sovrascrivere la lingua selezionata.
                self.assertIsNone(jarvis._risposta_rapida('Il PC ha lo schermo blu', lingua=lingua))
                self.assertIsNone(jarvis._risposta_rapida('Errore PC 0x0000007B', lingua=lingua))
                self.assertIn(jarvis._saluto_orario(lingua=lingua), jarvis._risposta_rapida('Who are you?', lingua=lingua))
                with patch.object(jarvis, 'crea_completamento', return_value=risposta('[]')) as crea:
                    res = self.client.post('/chat', json={
                        'cronologia': [{'role': 'user', 'content': 'Generate a quiz'}],
                        'studio': True, 'pdf_testo': 'Documento di prova', 'lingua': lingua,
                    })
                    self.assertEqual(res.status_code, 200)
                    self.assertEqual(res.get_data(as_text=True), '[]')
                    prompt = crea.call_args.kwargs['messages'][0]['content']
                    self.assertIn(jarvis.LINGUE_SUPPORTATE[lingua], prompt)
                    self.assertIn('mantenendo invariate le chiavi', prompt)
        self.assertIsNotNone(jarvis._risposta_rapida('Il PC ha lo schermo blu', lingua='it'))

    def test_limiti_risposta_breve_e_lunga(self):
        self.assertEqual(jarvis._limite_risposta('Spiegami i numeri primi in due frasi'), jarvis.MAX_RISPOSTA_BREVE)
        self.assertEqual(jarvis._limite_risposta('Aiutami con un esercizio in Python: somma due numeri'), jarvis.MAX_RISPOSTA)
        self.assertEqual(jarvis._limite_risposta('Spiegami in dettaglio la rivoluzione francese'), 2000)
        # La chat passa davvero il limite breve alla prima chiamata non-streaming.
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('Risposta di prova')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Spiegami i numeri primi in due frasi'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
            self.assertEqual(res.status_code, 200)
            self.assertEqual(crea.call_args.kwargs.get('max_tokens'), jarvis.MAX_RISPOSTA_BREVE)

    def test_studio_usa_documento_fornito(self):
        with patch.object(jarvis, 'crea_completamento', return_value=risposta('[]')) as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Genera un quiz'}],
                'studio': True, 'pdf_testo': 'Documento di prova scelto',
                'appunti': 'Altro documento non selezionato'
            })
            self.assertEqual(res.status_code, 200)
            system = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('Documento di prova scelto', system)
            self.assertNotIn('Altro documento non selezionato', system)
            self.assertIn('senza aggiungere fatti esterni', system)

    def test_meteo_espone_codice_senza_rimuovere_condizione(self):
        geografia = {'results': [{'latitude': 45, 'longitude': 12, 'name': 'Città', 'country': 'Italia'}]}
        previsioni = {'current': {'temperature_2m': 10, 'weather_code': 3, 'wind_speed_10m': 2},
                      'daily': {'temperature_2m_min': [5], 'temperature_2m_max': [12],
                                'precipitation_probability_max': [30]}}
        flussi = [io.BytesIO(json.dumps(x).encode()) for x in (geografia, previsioni)]
        with patch('app.urllib.request.urlopen', side_effect=flussi):
            res = self.client.get('/api/meteo?citta=Citta')
        self.assertEqual(res.status_code, 200)
        meteo = res.get_json()['meteo']
        self.assertEqual(meteo['codice_meteo'], 3)
        self.assertEqual(meteo['condizione'], 'nuvoloso')

    def test_appunti_prompt_preserva_dati_e_json(self):
        pacchetto = {'materia': 'Test', 'titolo': 'Test', 'sintesi': 'Gli appunti scelti sono di prova.',
                     'punti': [{'testo': 'Gli appunti scelti sono di prova', 'riferimento': '§1'}],
                     'parole_chiave': ['appunti'],
                     'flashcards': [], 'quiz': []}
        with patch.object(jarvis, 'crea_completamento', return_value=risposta(json.dumps(pacchetto))) as crea:
            res = self.client.post('/api/appunti/analizza', json={'testo': 'Gli appunti scelti sono di prova.'})
            self.assertEqual(res.status_code, 200)
            dati = res.get_json()
            self.assertTrue(dati['ok'])
            appunti = dati['appunti']
            self.assertIn('punti', appunti)
            self.assertIn('avvisi', appunti)
            self.assertTrue(appunti['controllo']['verificato'])
            prompt = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('appunti scelti sono di prova', prompt)
            self.assertIn('non inventare correzioni', prompt)
            self.assertIn('oggetto JSON valido', prompt)
            self.assertIn('marcatori', prompt)


if __name__ == '__main__':
    unittest.main()
