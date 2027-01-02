import os
import json
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")
import app as jarvis


class SseContract20261227Test(unittest.TestCase):
    def setUp(self):
        jarvis._reset_limiti_ip()
        self._semaphore_originale = jarvis._sse_worker_slots
        jarvis._sse_worker_slots = threading.BoundedSemaphore(jarvis.SSE_WORKER_LIMIT)

    def tearDown(self):
        jarvis._sse_worker_slots = self._semaphore_originale

    def test_primo_byte_e_data_lossless_per_newline_unicode_e_done(self):
        def produci():
            yield "caffè ☕\nseconda riga\n"

        stream = jarvis._sse_stream(produci)
        self.assertEqual(next(stream), ": ready\n\n")
        self.assertEqual(
            next(stream),
            'data: "caffè ☕\\nseconda riga\\n"\n\n',
        )
        self.assertEqual(next(stream), "event: done\ndata: \n\n")
        with self.assertRaises(StopIteration):
            next(stream)

    def test_framing_conserva_crlf_cr_virgolette_e_righe_vuote(self):
        originale = 'a\r\nb\rc\n\n"\\: heartbeat'
        evento = jarvis._sse_event_data(originale)
        self.assertTrue(evento.startswith("data: "))
        self.assertTrue(evento.endswith("\n\n"))
        self.assertEqual(json.loads(evento[len("data: "):-2]), originale)

    def test_heartbeat_immediato_e_periodico_con_provider_in_attesa(self):
        iniziato = threading.Event()
        sblocca = threading.Event()

        def produci():
            iniziato.set()
            sblocca.wait(1)
            yield "fine"

        with patch.object(jarvis, "SSE_HEARTBEAT_INTERVAL", 0.01):
            stream = jarvis._sse_stream(produci)
            self.assertEqual(next(stream), ": ready\n\n")
            # Avvia il worker e lascia il consumer in attesa del primo chunk.
            result = []
            errore = []

            def consuma():
                try:
                    result.append(next(stream))
                except Exception as exc:  # pragma: no cover - solo diagnostica
                    errore.append(exc)

            thread = threading.Thread(target=consuma)
            thread.start()
            self.assertTrue(iniziato.wait(1))
            time.sleep(0.03)
            # Il heartbeat è prodotto dal consumer; il chunk è ancora bloccato.
            self.assertEqual(result, [": heartbeat\n\n"])
            sblocca.set()
            thread.join(1)
            time.sleep(0.02)
            self.assertFalse(errore)
            self.assertIn(result[0], {": heartbeat\n\n", 'data: "fine"\n\n'})
            stream.close()

    def test_eccezione_del_worker_diventa_evento_dati_e_done(self):
        def produci():
            raise RuntimeError("upstream guasto")
            yield  # mantiene la funzione un generatore

        stream = jarvis._sse_stream(produci)
        next(stream)
        errore = next(stream)
        fine = next(stream)
        self.assertEqual(json.loads(errore[len("data: "):-2]), "Errore API: upstream guasto")
        self.assertEqual(fine, "event: done\ndata: \n\n")
        stream.close()

    def test_accettazione_sse_e_client_legacy_restano_distinti(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(
                message=SimpleNamespace(content="risposta legacy", tool_calls=None),
                finish_reason="stop",
            )]
        )
        payload = {"cronologia": [{"role": "user", "content": "Spiegami Python"}]}
        with patch.object(jarvis, "crea_completamento", return_value=response):
            legacy = jarvis.app.test_client().post("/chat", json=payload)
            sse = jarvis.app.test_client().post(
                "/chat", json=payload, headers={"Accept": "text/event-stream"}
            )
            legacy_body = legacy.get_data(as_text=True)
            sse_body = sse.get_data(as_text=True)
        self.assertEqual(legacy.mimetype, "text/plain")
        self.assertEqual(legacy_body, "risposta legacy")
        self.assertEqual(sse.mimetype, "text/event-stream")
        self.assertIn(": ready\n\n", sse_body)
        self.assertIn('data: "risposta legacy"\n\n', sse_body)
        self.assertIn("event: done\ndata: \n\n", sse_body)

    def test_studio_non_viene_convertito_in_sse(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="quiz studio"))]
        )
        with patch.object(jarvis, "crea_completamento", return_value=response):
            res = jarvis.app.test_client().post(
                "/chat",
                json={
                    "cronologia": [{"role": "user", "content": "Genera quiz"}],
                    "studio": True,
                    "pdf_testo": "Documento di prova",
                },
                headers={"Accept": "text/event-stream"},
            )
        self.assertEqual(res.mimetype, "text/plain")
        self.assertEqual(res.get_data(as_text=True), "quiz studio")

    def test_concorrenza_limitata_rifiuta_flusso_oltre_limite(self):
        jarvis._sse_worker_slots = threading.BoundedSemaphore(1)
        iniziato = threading.Event()
        sblocca = threading.Event()

        def produci_lento():
            iniziato.set()
            sblocca.wait(1)
            yield "ok"

        try:
            with patch.object(jarvis, "SSE_QUEUE_TIMEOUT", 0.01):
                primo = jarvis._sse_stream(produci_lento)
                self.assertEqual(next(primo), ": ready\n\n")
                ricevuto = []

                def consuma_primo():
                    ricevuto.append(next(primo))

                thread = threading.Thread(target=consuma_primo)
                thread.start()
                self.assertTrue(iniziato.wait(1))
                secondo = jarvis._sse_stream(lambda: iter(["secondo"]))
                self.assertEqual(next(secondo), ": ready\n\n")
                self.assertIn("troppi flussi simultanei", next(secondo))
                self.assertEqual(next(secondo), "event: done\ndata: \n\n")
                secondo.close()
                sblocca.set()
                thread.join(1)
                time.sleep(0.02)
                primo.close()
        finally:
            # tearDown ripristina il semaphore del processo di test.
            pass

    def test_abort_non_libera_slot_finche_il_provider_non_termina(self):
        slot = threading.BoundedSemaphore(1)
        jarvis._sse_worker_slots = slot
        iniziato = threading.Event()
        sblocca = threading.Event()

        def produci_lento():
            iniziato.set()
            sblocca.wait(2)
            yield "fine"

        with patch.object(jarvis, "SSE_HEARTBEAT_INTERVAL", 0.01), \
             patch.object(jarvis, "SSE_QUEUE_TIMEOUT", 0.01):
            primo = jarvis._sse_stream(produci_lento)
            self.assertEqual(next(primo), ": ready\n\n")
            self.assertEqual(next(primo), ": heartbeat\n\n")
            self.assertTrue(iniziato.is_set())
            primo.close()
            secondo = jarvis._sse_stream(lambda: iter(["secondo"]))
            self.assertEqual(next(secondo), ": ready\n\n")
            self.assertIn("troppi flussi simultanei", next(secondo))
            secondo.close()
            sblocca.set()
            limite = time.monotonic() + 1
            while not slot.acquire(blocking=False):
                self.assertLess(time.monotonic(), limite, "slot non rilasciato dopo fine provider")
                time.sleep(0.01)
            slot.release()


if __name__ == "__main__":
    unittest.main()
