import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")
import app as jarvis


class ChatProviderErrorsTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._reset_limiti_ip()

    def test_studio_risposta_provider_vuota_e_errore_leggibile_502(self):
        risposta_vuota = SimpleNamespace(choices=[])
        with patch.object(jarvis, "crea_completamento", return_value=risposta_vuota):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Genera un quiz"}],
                "studio": True,
                "pdf_testo": "Documento di prova",
            })

        self.assertEqual(res.status_code, 502)
        self.assertIn("Errore API", res.get_data(as_text=True))
        self.assertNotIn("<!doctype html", res.get_data(as_text=True).lower())

    def test_chat_provider_exception_diventa_testo_leggibile(self):
        with patch.object(jarvis, "crea_completamento", side_effect=RuntimeError("provider non disponibile")):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Spiegami Python"}],
                "modello": "openai/gpt-oss-20b",
            })

        self.assertEqual(res.status_code, 200)
        self.assertIn("Errore API: provider non disponibile", res.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
