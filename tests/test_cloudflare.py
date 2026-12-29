import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class _RispostaFinta:
    def __init__(self, corpo):
        self._corpo = corpo if isinstance(corpo, bytes) else corpo.encode('utf-8')

    def read(self):
        return self._corpo

    def __iter__(self):
        return iter(self._corpo.splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _errore_transitorio():
    errore = Exception("429 Provider returned error")
    errore.status_code = 429
    return errore


class CloudflareRipiegoTest(unittest.TestCase):
    def _abilita(self):
        return patch.multiple(
            jarvis,
            CLOUDFLARE_API_TOKEN='token-di-prova',
            CLOUDFLARE_ACCOUNT_ID='account-di-prova',
        )

    def test_nomi_cloudfare_gia_su_render_vengono_letti(self):
        with patch.dict(os.environ, {
            'CLOUDFLARE_API_TOKEN': '',
            'CLOUDFLARE_ACCOUNT_ID': '',
            'CLOUDFARE_API_TOKEN': 'token-render',
            'CLOUDFARE_ACCOUNT_ID': 'account-render',
        }):
            self.assertEqual(
                jarvis._valore_variabile('CLOUDFLARE_API_TOKEN', 'CLOUDFARE_API_TOKEN'),
                'token-render')
            self.assertEqual(
                jarvis._valore_variabile('CLOUDFLARE_ACCOUNT_ID', 'CLOUDFARE_ACCOUNT_ID'),
                'account-render')

    def test_etichetta_provider_non_contiene_segreti(self):
        import io as _io
        from contextlib import redirect_stdout
        buffer = _io.StringIO()
        with redirect_stdout(buffer):
            jarvis._segnala_provider('cloudflare', '@cf/qwen/qwen3.8-27b', 'testo')
        riga = buffer.getvalue()
        self.assertIn('JARVIS_PROVIDER provider=cloudflare', riga)
        self.assertIn('@cf/qwen/qwen3.8-27b', riga)
        self.assertNotIn('token', riga.lower())

    def test_senza_variabili_cloudflare_e_inerte(self):
        with patch.multiple(jarvis, CLOUDFLARE_API_TOKEN='', CLOUDFLARE_ACCOUNT_ID=''):
            self.assertFalse(jarvis._cloudflare_attivo())

    def test_con_variabili_cloudflare_e_attivo(self):
        with self._abilita():
            self.assertTrue(jarvis._cloudflare_attivo())

    def test_testo_ripiega_su_cloudflare_quando_openrouter_si_blocca(self):
        finto = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: (_ for _ in ()).throw(_errore_transitorio())
        )))
        corpo = {"success": True, "result": {"choices": [
            {"message": {"content": "Risposta di riserva"}, "finish_reason": "stop"}
        ]}, "choices": [{"message": {"content": "Risposta di riserva"}, "finish_reason": "stop"}]}
        with self._abilita(), patch.object(jarvis, '_client_openrouter', finto), \
                patch.object(jarvis, '_modelli_testo_openrouter', return_value=['modello-prova']), \
                patch('app.urllib.request.urlopen', return_value=_RispostaFinta(json.dumps(corpo))):
            esito = jarvis.crea_completamento(model='openai/gpt-oss-20b', messages=[{"role": "user", "content": "ciao"}])
        self.assertEqual(esito.choices[0].message.content, "Risposta di riserva")

    def test_conversione_risposta_cloudflare(self):
        oggetto = jarvis._risposta_cloudflare_a_oggetto(
            {"choices": [{"message": {"content": "ciao"}, "finish_reason": "stop"}]})
        self.assertEqual(oggetto.choices[0].message.content, "ciao")
        self.assertEqual(oggetto.choices[0].finish_reason, "stop")

    def test_streaming_cloudflare_rende_pezzi(self):
        righe = [
            'data: {"choices":[{"delta":{"content":"Par"}}]}',
            'data: {"choices":[{"delta":{"content":"te"}}]}',
            'data: [DONE]',
        ]
        corpo = ("\n".join(righe) + "\n").encode('utf-8')
        with self._abilita(), patch('app.urllib.request.urlopen', return_value=_RispostaFinta(corpo)):
            pezzi = list(jarvis._flusso_cloudflare(
                [{"role": "user", "content": "ciao"}], 100, "@cf/qwen/qwen3.8-27b"))
        self.assertEqual("".join(pezzi), "Parte")

    def test_chat_vuota_ripiega_in_streaming(self):
        vuota = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="", tool_calls=None), finish_reason="stop")])

        def _flusso_finto(modello, messaggi, prima_risposta=True, max_tokens=None, lingua="it", **kwargs):
            yield "Risposta in streaming"

        client = jarvis.app.test_client()
        with patch.object(jarvis, 'crea_completamento', return_value=vuota), \
                patch.object(jarvis, 'flusso_completo', side_effect=_flusso_finto):
            res = client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Spiegami Python in modo lungo"}],
                "modello": "openai/gpt-oss-20b",
            })
        self.assertEqual(res.status_code, 200)
        self.assertIn("Risposta in streaming", res.get_data(as_text=True))


if __name__ == '__main__':
    unittest.main()
