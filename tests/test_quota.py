import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class QuotaTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._contatore_chiamate.update({"giorno": None, "usate": 0})

    def test_senza_openrouter_non_conta_e_dice_non_disponibile(self):
        with patch.object(jarvis, '_client_openrouter', None):
            jarvis._registra_chiamata()
            stato = jarvis._stato_quota()
        self.assertFalse(stato['attivo'])
        self.assertIsNone(stato['rimaste'])
        self.assertEqual(jarvis._contatore_chiamate['usate'], 0)

    def test_con_openrouter_conta_e_scala(self):
        with patch.object(jarvis, '_client_openrouter', object()):
            jarvis._registra_chiamata()
            jarvis._registra_chiamata()
            stato = jarvis._stato_quota()
        self.assertTrue(stato['attivo'])
        self.assertTrue(stato['stima'])
        self.assertEqual(stato['usate'], 2)
        self.assertEqual(stato['rimaste'], jarvis.QUOTA_GIORNALIERA_GRATUITA - 2)

    def test_avvisi_quando_quota_scarseggia_o_finisce(self):
        with patch.object(jarvis, '_client_openrouter', object()):
            jarvis._contatore_chiamate.update({"giorno": jarvis._giorno_utc(), "usate": 45})
            stato = jarvis._stato_quota()
            self.assertEqual(stato['rimaste'], 5)
            self.assertIn('Attenzione', stato['messaggio'])
            jarvis._contatore_chiamate['usate'] = 99
            stato = jarvis._stato_quota()
            self.assertEqual(stato['rimaste'], 0)
            self.assertIn('finita', stato['messaggio'])

    def test_endpoint_quota_non_espone_chiave(self):
        with patch.object(jarvis, '_client_openrouter', object()):
            jarvis._registra_chiamata()
            res = self.client.get('/api/quota')
        self.assertEqual(res.status_code, 200)
        dati = res.get_json()
        self.assertEqual(dati['limite'], 50)
        self.assertNotIn('key', str(dati).lower().replace('chiave', ''))
        self.assertNotIn(jarvis.OPENROUTER_API_KEY or 'nessuna-chiave-di-prova', res.get_data(as_text=True))

    def test_crea_completamento_registra_la_chiamata(self):
        finto = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(choices=[])
        )))
        with patch.object(jarvis, '_client_openrouter', finto):
            jarvis.crea_completamento(model='openai/gpt-oss-20b', messages=[])
        self.assertEqual(jarvis._contatore_chiamate['usate'], 1)


if __name__ == '__main__':
    unittest.main()
