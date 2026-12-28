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


DOCUMENTO = (
    "La Rivoluzione francese scoppiò nel 1789. "
    "Gli Stati Generali furono convocati da Luigi XVI a Versailles. "
    "Il Terzo Stato protestò contro le tasse ingiuste e i privilegi nobiliari. "
    "La presa della Bastiglia avvenne il 14 luglio 1789."
)


class VerificaPacchettoTest(unittest.TestCase):
    def _pacchetto_base(self):
        return jarvis._normalizza_pacchetto_studio({
            'materia': 'Storia',
            'titolo': 'Rivoluzione francese',
            'sintesi': 'La Rivoluzione francese scoppiò nel 1789.',
            'punti': [
                {'testo': 'La Rivoluzione francese scoppiò nel 1789', 'riferimento': '§1'},
                {'testo': 'La presa della Bastiglia avvenne il 14 luglio 1789', 'riferimento': '§1'},
            ],
            'parole_chiave': ['Rivoluzione', 'Bastiglia'],
            'flashcards': [
                {'fronte': 'Quando scoppiò la Rivoluzione francese?', 'retro': 'Nel 1789', 'riferimento': '§1'},
            ],
            'quiz': [
                {'domanda': 'Quando fu presa la Bastiglia?', 'opzioni': ['Il 14 luglio 1789', 'Il 2 dicembre 1804', 'Il 5 maggio 1821', 'Il 9 novembre 1799'],
                 'corretta': 0, 'spiegazione': 'La presa della Bastiglia avvenne il 14 luglio 1789.', 'riferimento': '§1'},
            ],
        })

    def test_contenuto_fedele_viene_mantenuto(self):
        pacchetto = self._pacchetto_base()
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO)
        self.assertEqual(len(verificato['punti']), 2)
        self.assertEqual(len(verificato['flashcards']), 1)
        self.assertEqual(len(verificato['quiz']), 1)
        self.assertTrue(verificato['controllo']['verificato'])
        self.assertEqual(verificato['controllo']['avvisi'], 0)

    def test_affermazione_inventata_viene_rimossa(self):
        pacchetto = self._pacchetto_base()
        pacchetto['punti'].append({
            'testo': 'Napoleone Bonaparte conquistò la Luna con razzi a vapore nel 1850',
            'riferimento': '§1',
        })
        pacchetto['flashcards'].append({
            'fronte': 'Chi conquistò la Luna nel 1850?', 'retro': 'Napoleone Bonaparte',
            'riferimento': '§1',
        })
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO)
        testi_punti = ' '.join(p['testo'] for p in verificato['punti'])
        self.assertNotIn('Luna', testi_punti)
        fronti = ' '.join(c['fronte'] for c in verificato['flashcards'])
        self.assertNotIn('Luna', fronti)
        self.assertTrue(any('non supportato' in a for a in verificato['avvisi']))

    def test_numero_e_data_alterati_vengono_segnalati(self):
        pacchetto = self._pacchetto_base()
        pacchetto['punti'].append({
            'testo': 'La presa della Bastiglia avvenne il 14 luglio 1492 secondo gli appunti',
            'riferimento': '§1',
        })
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO)
        self.assertTrue(any('1492' in a for a in verificato['avvisi']))

    def test_nome_proprio_inventato_viene_segnalato(self):
        pacchetto = self._pacchetto_base()
        pacchetto['sintesi'] = 'La Rivoluzione fu guidata da Zorblax il Grande nel 1789.'
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO)
        self.assertTrue(any('Zorblax' in a for a in verificato['avvisi']))

    def test_riferimento_inesistente_viene_rimosso(self):
        segmenti = [
            {'pagina': 1, 'paragrafo': 1, 'testo': DOCUMENTO, 'riferimento': 'p.1 §1'},
            {'pagina': 2, 'paragrafo': 1, 'testo': 'Seconda pagina di prova.', 'riferimento': 'p.2 §1'},
        ]
        pacchetto = self._pacchetto_base()
        pacchetto['punti'][0]['riferimento'] = 'p.1 §1'
        pacchetto['punti'][1]['riferimento'] = 'p.9 §7'
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO, segmenti=segmenti)
        self.assertEqual(verificato['punti'][0]['riferimento'], 'p.1 §1')
        self.assertEqual(verificato['punti'][1]['riferimento'], '')
        self.assertTrue(any('p.9 §7' in a for a in verificato['avvisi']))

    def test_parola_chiave_assente_viene_rimossa(self):
        pacchetto = self._pacchetto_base()
        pacchetto['parole_chiave'] = ['Rivoluzione', 'astronave']
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO)
        self.assertEqual(verificato['parole_chiave'], ['Rivoluzione'])
        self.assertTrue(any('astronave' in a for a in verificato['avvisi']))

    def test_trascrizione_incerta_viene_marcata(self):
        pacchetto = self._pacchetto_base()
        verificato = jarvis._verifica_pacchetto(pacchetto, DOCUMENTO, trascrizione_incerta=True)
        self.assertTrue(verificato['controllo']['trascrizione_incerta'])
        self.assertTrue(any('Trascrizione incerta' in a for a in verificato['avvisi']))


class SegmentiTest(unittest.TestCase):
    def test_pagine_e_paragrafi_reali(self):
        class PaginaFinta:
            def __init__(self, testo):
                self._testo = testo

            def extract_text(self):
                return self._testo

        class ReaderFinto:
            pages = [
                PaginaFinta('Primo paragrafo.\n\nSecondo paragrafo della prima pagina.'),
                PaginaFinta('Paragrafo della seconda pagina.'),
            ]

        pagine = jarvis._pagine_da_reader(ReaderFinto())
        self.assertEqual([p['pagina'] for p in pagine], [1, 2])
        segmenti = jarvis._segmenti_da_pagine(pagine)
        riferimenti = [s['riferimento'] for s in segmenti]
        self.assertEqual(riferimenti, ['p.1 §1', 'p.1 §2', 'p.2 §1'])
        marcato = jarvis._testo_con_marcatori(segmenti)
        self.assertIn('[p.2 §1]', marcato)
        riletti = jarvis._segmenti_da_testo_marcato(marcato)
        self.assertEqual([s['riferimento'] for s in riletti], riferimenti)


class EndpointAntiErroriTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()

    def test_endpoint_applica_il_controllo(self):
        pacchetto = {
            'materia': 'Storia', 'titolo': 'Rivoluzione francese',
            'sintesi': 'La Rivoluzione francese scoppiò nel 1789.',
            'punti': [
                {'testo': 'La Rivoluzione francese scoppiò nel 1789', 'riferimento': '§1'},
                {'testo': 'I dinosauri costruirono piramidi di cristallo nel deserto del Sahara', 'riferimento': '§1'},
            ],
            'parole_chiave': ['Rivoluzione'],
            'flashcards': [],
            'quiz': [],
        }
        with patch.object(jarvis, 'crea_completamento', return_value=risposta(json.dumps(pacchetto))):
            res = self.client.post('/api/appunti/analizza', json={'testo': DOCUMENTO})
        self.assertEqual(res.status_code, 200)
        appunti = res.get_json()['appunti']
        testi = ' '.join(p['testo'] for p in appunti['punti'])
        self.assertNotIn('dinosauri', testi)
        self.assertTrue(appunti['controllo']['verificato'])
        self.assertTrue(any('non supportato' in a for a in appunti['avvisi']))

    def test_endpoint_con_riferimenti_pagina(self):
        pacchetto = {
            'materia': 'Storia', 'titolo': 'Rivoluzione francese',
            'sintesi': 'La Rivoluzione francese scoppiò nel 1789.',
            'punti': [{'testo': 'La Rivoluzione francese scoppiò nel 1789', 'riferimento': 'p.2 §1'}],
            'parole_chiave': ['Rivoluzione'],
            'flashcards': [],
            'quiz': [],
        }
        testo_marcato = '[p.1 §1] Introduzione.\n[p.2 §1] ' + DOCUMENTO
        with patch.object(jarvis, 'crea_completamento', return_value=risposta(json.dumps(pacchetto))) as crea:
            res = self.client.post('/api/appunti/analizza', json={
                'testo': DOCUMENTO,
                'testo_con_riferimenti': testo_marcato,
            })
        self.assertEqual(res.status_code, 200)
        appunti = res.get_json()['appunti']
        self.assertEqual(appunti['punti'][0]['riferimento'], 'p.2 §1')
        prompt = crea.call_args.kwargs['messages'][0]['content']
        self.assertIn('[p.2 §1]', prompt)


    def test_se_analisi_fallisce_usa_ripiego_piu_corto(self):
        corto = {
            'titolo': 'Rivoluzione francese',
            'sintesi': 'La Rivoluzione francese scoppiò nel 1789.',
            'punti': [{'testo': 'La Rivoluzione francese scoppiò nel 1789', 'riferimento': '§1'}],
            'parole_chiave': [], 'flashcards': [], 'quiz': [],
        }
        with patch.object(jarvis, 'crea_completamento', side_effect=[risposta('non sono JSON'), risposta(json.dumps(corto))]):
            res = self.client.post('/api/appunti/analizza', json={'testo': DOCUMENTO})
        self.assertEqual(res.status_code, 200)
        appunti = res.get_json()['appunti']
        self.assertIn('1789', appunti['sintesi'])
        self.assertTrue(any('versione più corta' in a for a in appunti['avvisi']))

    def test_se_analisi_fallisce_del_tutto_restituisce_testo_letto(self):
        with patch.object(jarvis, 'crea_completamento', side_effect=RuntimeError('provider giu')):
            res = self.client.post('/api/appunti/analizza', json={'testo': DOCUMENTO})
        self.assertEqual(res.status_code, 200)
        dati = res.get_json()
        self.assertTrue(dati['ok'])
        self.assertIn('Rivoluzione francese', dati['appunti']['sintesi'])
        self.assertTrue(dati['appunti']['punti'])
        self.assertTrue(any('analisi automatica non è riuscita' in a for a in dati['appunti']['avvisi']))


if __name__ == '__main__':
    unittest.main()
