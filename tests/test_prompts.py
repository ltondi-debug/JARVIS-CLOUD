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

    def test_appunti_prompt_preserva_dati_e_json(self):
        pacchetto = {'materia': 'Test', 'titolo': 'Test', 'sintesi': 'Sintesi di prova',
                     'flashcards': [], 'quiz': []}
        with patch.object(jarvis, 'crea_completamento', return_value=risposta(json.dumps(pacchetto))) as crea:
            res = self.client.post('/api/appunti/analizza', json={'testo': 'Appunti scelti di prova'})
            self.assertEqual(res.status_code, 200)
            self.assertTrue(res.get_json()['ok'])
            prompt = crea.call_args.kwargs['messages'][0]['content']
            self.assertIn('Appunti scelti di prova', prompt)
            self.assertIn('non inventare correzioni', prompt)
            self.assertIn('oggetto JSON valido', prompt)


if __name__ == '__main__':
    unittest.main()
