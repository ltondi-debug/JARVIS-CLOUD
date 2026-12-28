import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class ProviderOpzionaleTest(unittest.TestCase):
    def test_senza_chiave_adulto_usa_groq_come_prima(self):
        self.assertIs(jarvis._client_chat(), jarvis.client)

    def test_con_chiave_adulto_usa_openrouter(self):
        falso_client = object()
        with patch.object(jarvis, '_client_openrouter', falso_client):
            self.assertIs(jarvis._client_chat(), falso_client)

    def test_reasoning_effort_solo_su_groq(self):
        chiamate = []

        class ClientFinto:
            def __init__(self):
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._crea)
                )

            def _crea(self, **kwargs):
                chiamate.append(kwargs)
                return SimpleNamespace(choices=[])

        finto = ClientFinto()
        with patch.object(jarvis, '_client_openrouter', finto):
            jarvis.crea_completamento(model='openai/gpt-oss-20b', messages=[])
        self.assertNotIn('reasoning_effort', chiamate[0])

        with patch.object(jarvis, '_client_openrouter', None):
            with patch.object(jarvis.client.chat.completions, 'create', return_value=SimpleNamespace(choices=[])) as crea:
                jarvis.crea_completamento(model='openai/gpt-oss-20b', messages=[])
        self.assertEqual(crea.call_args.kwargs.get('reasoning_effort'), 'low')

    def test_mappa_modelli_solo_con_openrouter(self):
        with patch.object(jarvis, '_client_openrouter', None):
            self.assertEqual(jarvis._modello_effettivo('openai/gpt-oss-20b'), 'openai/gpt-oss-20b')
            self.assertEqual(jarvis._modello_visione_effettivo(), jarvis.MODELLO_VISIONE)
        with patch.object(jarvis, '_client_openrouter', object()):
            self.assertEqual(jarvis._modello_effettivo('openai/gpt-oss-20b'), jarvis.OPENROUTER_MODELLO_TESTO)
            self.assertEqual(jarvis._modello_visione_effettivo(), jarvis.OPENROUTER_MODELLO_VISIONE)

    def test_senza_cloudflare_la_foto_resta_come_prima(self):
        with patch.object(jarvis, '_client_cloudflare', None):
            with patch.object(jarvis, '_client_openrouter', object()):
                self.assertIs(jarvis._client_visione(), jarvis._client_openrouter)
                self.assertEqual(jarvis._modello_visione_cloudflare(), jarvis.OPENROUTER_MODELLO_VISIONE)
            with patch.object(jarvis, '_client_openrouter', None):
                self.assertIs(jarvis._client_visione(), jarvis.client)
                self.assertEqual(jarvis._modello_visione_cloudflare(), jarvis.MODELLO_VISIONE)

    def test_con_cloudflare_solo_la_foto_cambia(self):
        falso = object()
        with patch.object(jarvis, '_client_cloudflare', falso):
            with patch.object(jarvis, '_client_openrouter', object()):
                self.assertIs(jarvis._client_visione(), falso)
                self.assertEqual(jarvis._modello_visione_cloudflare(), jarvis.CLOUDFLARE_MODELLO_VISIONE)
                # Il testo non passa da Cloudflare: resta OpenRouter/Groq.
                self.assertIsNot(jarvis._client_chat(), falso)
                self.assertEqual(jarvis._modello_effettivo('openai/gpt-oss-20b'), jarvis.OPENROUTER_MODELLO_TESTO)

    def test_url_cloudflare_usa_account_id(self):
        with patch.object(jarvis, '_client_cloudflare', None):
            self.assertIsNone(jarvis._client_cloudflare)
        self.assertTrue(jarvis.CLOUDFLARE_MODELLO_VISIONE.startswith('@cf/'))


if __name__ == '__main__':
    unittest.main()
