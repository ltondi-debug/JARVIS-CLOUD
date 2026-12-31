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

    def test_streaming_cloudflare_con_content_numerico(self):
        # Cloudflare a volte manda i token numerici come numeri JSON:
        # "42" arriva come 42. Il parser deve rimetterli come testo.
        righe = [
            'data: {"choices":[{"delta":{"content":"La risposta e "}}]}',
            '',
            'data: {"choices":[{"delta":{"content":42}}]}',
            '',
            'data: {"choices":[{"delta":{"content":"."}}]}',
            '',
            'data: [DONE]',
            '',
        ]
        corpo = ("\n".join(righe) + "\n").encode('utf-8')
        with self._abilita(), patch('app.urllib.request.urlopen', return_value=_RispostaFinta(corpo)):
            pezzi = list(jarvis._flusso_cloudflare(
                [{"role": "user", "content": "Quanto fa 17 + 25?"}], 100, "@cf/google/gemma-4-26b-a4b-it"))
        self.assertEqual("".join(pezzi), "La risposta e 42.")

    def test_streaming_cloudflare_con_evento_spezzato_e_campi_diversi(self):
        # Evento SSE spezzato su due righe fisiche + testo in campo text
        # e in delta come lista di parti: tutto deve essere recuperato.
        corpo = (
            'data: {"choices":[{"delta":{"content":\n'
            'data: "Ciao "}}]}\n'
            '\n'
            'data: {"choices":[{"delta":{"content":[{"type":"text","text":"mondo"}]}}]}\n'
            '\n'
            'data: {"choices":[{"text":"!"}]}\n'
            '\n'
            'data: [DONE]\n'
            '\n'
        ).encode('utf-8')
        with self._abilita(), patch('app.urllib.request.urlopen', return_value=_RispostaFinta(corpo)):
            pezzi = list(jarvis._flusso_cloudflare(
                [{"role": "user", "content": "ciao"}], 100, "@cf/google/gemma-4-26b-a4b-it"))
        self.assertEqual("".join(pezzi), "Ciao mondo!")

    def test_streaming_vuoto_ripiega_su_chiamata_semplice(self):
        # Primo streaming vuoto (caso Gemma forzato): il ripiego
        # non-streaming deve restituire il testo, mai il vuoto.
        corpo_stream = b'data: {"choices":[{"delta":{"content":""}}]}\n\ndata: [DONE]\n\n'
        corpo_semplice = json.dumps({"choices": [
            {"message": {"content": "42"}, "finish_reason": "stop"}]}).encode('utf-8')
        chiamate = {'n': 0}

        def _urlopen_finta(*args, **kwargs):
            chiamate['n'] += 1
            corpo = corpo_stream if chiamate['n'] == 1 else corpo_semplice
            return _RispostaFinta(corpo)

        with self._abilita(), patch('app.urllib.request.urlopen', side_effect=_urlopen_finta):
            pezzi = list(jarvis._flusso_cloudflare_con_ripiego(
                [{"role": "user", "content": "Quanto fa 17 + 25?"}], 800, "@cf/google/gemma-4-26b-a4b-it"))
        self.assertEqual("".join(pezzi).strip(), "42")
        self.assertEqual(chiamate['n'], 2)

    def test_streaming_e_ripiego_vuoti_danno_errore_chiaro(self):
        corpo_vuoto = b'data: {"choices":[{"delta":{"content":""}}]}\n\ndata: [DONE]\n\n'
        corpo_semplice_vuoto = json.dumps({"choices": [
            {"message": {"content": ""}, "finish_reason": "stop"}]}).encode('utf-8')
        chiamate = {'n': 0}

        def _urlopen_finta(*args, **kwargs):
            chiamate['n'] += 1
            corpo = corpo_vuoto if chiamate['n'] == 1 else corpo_semplice_vuoto
            return _RispostaFinta(corpo)

        with self._abilita(), patch('app.urllib.request.urlopen', side_effect=_urlopen_finta):
            with self.assertRaises(RuntimeError):
                list(jarvis._flusso_cloudflare_con_ripiego(
                    [{"role": "user", "content": "ciao"}], 800, "@cf/google/gemma-4-26b-a4b-it"))

    def test_flusso_completo_vuoto_mostra_errore_non_vuoto(self):
        def _chunk_vuoto(*args, **kwargs):
            yield SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content=""), finish_reason="stop")])

        with patch.object(jarvis, 'crea_completamento', side_effect=_chunk_vuoto):
            testo = "".join(jarvis.flusso_completo(
                "openai/gpt-oss-20b", [{"role": "user", "content": "ciao"}]))
        # Niente "Errore API: il modello di riserva..." davanti a Lorenzo:
        # messaggio gentile, mai vuoto.
        self.assertNotIn("Errore API", testo)
        self.assertIn("Mi scusi, signore", testo)
        self.assertTrue(testo.strip())

    def test_appunti_da_foto_in_errore_usa_ripiego_cloudflare(self):
        # La visione principale cade: il ripiego Cloudflare non-streaming
        # deve fornire la trascrizione e l'analisi deve completarsi,
        # invece di chiudere la connessione senza risposta.
        trascrizione = "La fotosintesi avviene nei cloroplasti grazie alla clorofilla."
        pacchetto = {
            'materia': 'Scienze', 'titolo': 'Fotosintesi',
            'sintesi': trascrizione,
            'punti': [{'testo': trascrizione, 'riferimento': '§1'}],
            'parole_chiave': ['fotosintesi'], 'flashcards': [], 'quiz': [],
        }
        risposta_cf = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=trascrizione, tool_calls=None),
            finish_reason="stop")])
        risposta_analisi = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(pacchetto), tool_calls=None),
            finish_reason="stop")])
        client = jarvis.app.test_client()
        with self._abilita(), \
                patch.object(jarvis, '_crea_visione_con_fallback', side_effect=RuntimeError("connessione chiusa")), \
                patch.object(jarvis, '_crea_cloudflare', return_value=risposta_cf) as crea_cf, \
                patch.object(jarvis, 'crea_completamento', return_value=risposta_analisi):
            # Il corpo SSE va consumato qui dentro: il worker gira in un
            # thread e deve vedere ancora le patch attive.
            res = client.post('/api/appunti/analizza', json={
                'testo': '', 'immagine': 'data:image/png;base64,QUJD',
                'nome_file': 'appunti.png',
            }, headers={'Accept': 'text/event-stream'})
            self.assertEqual(res.status_code, 200)
            corpo = res.get_data(as_text=True)
        self.assertIn('\\u0022ok\\u0022: true', corpo.replace('"', '\\u0022')) if False else self.assertTrue('"ok": true' in corpo or '\\"ok\\": true' in corpo)
        self.assertIn('Fotosintesi', corpo)
        crea_cf.assert_called_once()


if __name__ == '__main__':
    unittest.main()
