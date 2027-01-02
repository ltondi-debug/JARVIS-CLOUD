import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")
import app as jarvis


def _chunk(testo, fine=None):
    return SimpleNamespace(choices=[SimpleNamespace(
        delta=SimpleNamespace(content=testo, tool_calls=None),
        finish_reason=fine,
    )])


def _risposta(testo):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=testo, tool_calls=None),
        finish_reason="stop",
    )])


class PercorsoVeloceTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._reset_limiti_ip()

    def test_domanda_semplice_streaming_immediato_e_prompt_leggero(self):
        chiamate = []

        def mock_crea(max_tokens=None, **kwargs):
            chiamate.append((max_tokens, kwargs))
            if kwargs.get("stream"):
                return iter([
                    _chunk("Buongiorno. "),
                    _chunk("Un browser serve per navigare."),
                    _chunk("", fine="stop"),
                ])
            return _risposta("non doveva partire la chiamata non-streaming")

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Cos'è un browser? Rispondi in modo breve."}],
                "modello": "openrouter/free", "livello": "superiori", "lingua": "it", "appunti": "",
            }, headers={"Accept": "text/event-stream"})
            corpo = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(chiamate), 1, "una sola chiamata, in streaming vero")
        max_tokens, kwargs = chiamate[0]
        self.assertTrue(kwargs.get("stream"))
        self.assertEqual(max_tokens, jarvis.MAX_RISPOSTA_BREVE)
        # Solo la calcolatrice: niente ricerca web per una domanda di cultura generale.
        self.assertEqual(
            [t["function"]["name"] for t in kwargs.get("tools") or []],
            ["calcola_espressione"],
        )
        system = kwargs["messages"][0]["content"]
        self.assertIn("ACCURATEZZA (risposta rapida)", system)
        self.assertNotIn("buco nero", system)
        self.assertNotIn("APPUNTI DI PROVA", system)
        self.assertIn("Un browser serve per navigare.", corpo)
        self.assertIn("event: done", corpo)

    def test_domanda_attuale_tiene_anche_la_ricerca_web(self):
        chiamate = []

        def mock_crea(max_tokens=None, **kwargs):
            chiamate.append(kwargs)
            return iter([_chunk("Notizia di prova.", fine="stop")])

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Dammi le ultime notizie sul meteo"}],
                "modello": "openrouter/free", "appunti": "",
            }, headers={"Accept": "text/event-stream"})
            res.get_data(as_text=True)
        self.assertEqual(
            [t["function"]["name"] for t in chiamate[0].get("tools") or []],
            ["cerca_sul_web", "calcola_espressione"],
        )

    def test_con_appunti_veri_resta_il_percorso_completo(self):
        chiamate = []

        def mock_crea(max_tokens=None, **kwargs):
            chiamate.append(kwargs)
            return _risposta("Risposta di prova")

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Cos'è un browser? Rispondi in modo breve."}],
                "modello": "openrouter/free", "appunti": "Appunti veri sulla fotosintesi",
            })
            corpo = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(corpo, "Risposta di prova")
        system = chiamate[0]["messages"][0]["content"]
        self.assertIn("fotosintesi", system)
        self.assertIn("buco nero", system)

    def test_limite_medio_per_domanda_guadagnare_dalle_app(self):
        self.assertEqual(
            jarvis._limite_risposta("Come si fa a guadagnare soldi dalle applicazioni? Spiegami in modo pratico"),
            jarvis.MAX_RISPOSTA_MEDIA,
        )
        self.assertTrue(jarvis._domanda_veloce("Come si fa a guadagnare soldi dalle applicazioni?"))
        self.assertFalse(jarvis._domanda_veloce("Aiutami con un esercizio in Python: somma due numeri"))

    def test_tool_calcolo_in_streaming_viene_eseguito_e_continuato(self):
        # Regressione Ultra: sulla sonda il modello chiede calcola_espressione
        # in streaming senza testo. Il percorso veloce deve eseguire il tool
        # e continuare la conversazione, mai mostrare l'errore secco.
        def _chunk_tool(nome, argomenti, fine=None):
            return SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content="", tool_calls=[
                    SimpleNamespace(index=0, id="call_1", function=SimpleNamespace(name=nome, arguments=argomenti)),
                ]),
                finish_reason=fine,
            )])

        chiamate = []

        def mock_crea(max_tokens=None, **kwargs):
            chiamate.append(kwargs)
            if kwargs.get("stream") and kwargs.get("tools"):
                return iter([_chunk_tool("calcola_espressione", '{"espressione": "17 + 25"}', fine="tool_calls")])
            if kwargs.get("stream"):
                return iter([_chunk("Il risultato è 42.", fine="stop")])
            return _risposta("non doveva partire la chiamata non-streaming")

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "17 + 25?"}],
                "modello": "openrouter/free", "livello": "superiori", "lingua": "it", "appunti": "",
            }, headers={"Accept": "text/event-stream"})
            corpo = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertIn("Il risultato è 42.", corpo)
        self.assertNotIn("ha chiesto uno strumento", corpo)
        messaggi_finali = chiamate[-1]["messages"]
        self.assertTrue(any(
            m.get("role") == "tool" and m.get("content") == "42"
            for m in messaggi_finali if isinstance(m, dict)
        ))

    def test_flusso_interrotto_senza_length_non_mostra_coda_a_meta_parola(self):
        # Regressione Linux: il flusso si interrompe senza finish_reason=length
        # (interruzione provider/riserva) a meta frase ("**kernel").
        # La coda incompleta NON deve mai essere mostrata: la risposta chiude
        # pulita all'ultima frase completa, niente parola tagliata.
        completo = (
            "Buon pomeriggio. Linux non è un singolo sistema operativo come lo "
            "intendiamo comunemente parlando di Windows o macOS; "
            "tecnicamente, Linux è un **kernel"
        )

        def mock_crea(max_tokens=None, **kwargs):
            if kwargs.get("stream"):
                return iter([_chunk(completo)])
            return _risposta("non doveva partire la chiamata non-streaming")

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "cos e linux"}],
                "modello": "openrouter/free", "livello": "superiori", "lingua": "it", "appunti": "",
            }, headers={"Accept": "text/event-stream"})
            corpo = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("**kernel", corpo)
        self.assertNotIn("tecnicamente, Linux è un", corpo)
        self.assertIn("Buon pomeriggio.", corpo)
        self.assertIn("Windows o macOS", corpo)
        self.assertNotIn("scrivi continua", corpo.lower())
        self.assertNotIn("Errore API", corpo)

    def test_frammento_con_virgola_finale_non_streaming_non_arriva_in_chat(self):
        # Regressione 31 dic 14:25 Roma: la riserva risponde in non-streaming
        # "stop" con un frammento che finisce a virgola
        # ("...è fondamentale fare ,"). Quel frammento NON deve mai arrivare
        # in chat: resta solo la frase completa prima della virgola.
        frammento = (
            "Certamente, Lorenzo. Per un tecnico informatico con i suoi "
            "interessi, è fondamentale fare ,"
        )

        def mock_crea(max_tokens=None, **kwargs):
            return _risposta(frammento)

        with patch.object(jarvis, "crea_completamento", side_effect=mock_crea):
            res = self.client.post("/chat", json={
                "cronologia": [{"role": "user", "content": "Spiegami Python in modo lungo e completo"}],
                "modello": "openrouter/free", "livello": "superiori", "lingua": "it", "appunti": "",
            })
            corpo = res.get_data(as_text=True)
        self.assertEqual(res.status_code, 200)
        self.assertNotIn("è fondamentale fare", corpo)
        self.assertNotIn("fare ,", corpo)
        self.assertIn("Certamente, Lorenzo.", corpo)
        self.assertTrue(corpo.strip().endswith("."), corpo)
        self.assertNotIn("Errore API", corpo)

    def test_chiudi_coda_corto_con_virgola_taglia_alla_frase_completa(self):
        testo = "Certamente, Lorenzo. Per un tecnico, è fondamentale fare ,"
        chiuso = jarvis._chiudi_coda_tronca(testo)
        self.assertEqual(chiuso, "Certamente, Lorenzo.")


if __name__ == "__main__":
    unittest.main()
