import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")
import app as jarvis


def _risposta(testo="Risposta di prova"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=testo, tool_calls=None),
        finish_reason="stop",
    )])


def _payload(domanda="Che cosa è un buco nero?", **extra):
    dati = {
        "cronologia": [{"role": "user", "content": domanda}],
        "modello": "openai/gpt-oss-20b",
        "appunti": "Appunti di prova",
    }
    dati.update(extra)
    return dati


class LimiteIpChatTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._reset_limiti_ip()

    def tearDown(self):
        jarvis._reset_limiti_ip()

    def test_tetto_giornaliero_blocca_senza_chiamare_il_modello(self):
        with patch.object(jarvis, "LIMITE_IP_GIORNO", 2), \
             patch.object(jarvis, "LIMITE_IP_MINUTO", 100), \
             patch.object(jarvis, "crea_completamento", return_value=_risposta()) as crea:
            for atteso in (200, 200):
                res = self.client.post("/chat", json=_payload())
                self.assertEqual(res.status_code, atteso)
                self.assertEqual(res.get_data(as_text=True), "Risposta di prova")
            bloccata = self.client.post("/chat", json=_payload())
            self.assertEqual(bloccata.status_code, 200)
            corpo = bloccata.get_data(as_text=True)
            self.assertIn("Mi scusi, signore", corpo)
            self.assertIn("limite giornaliero", corpo)
            self.assertEqual(bloccata.headers.get("Retry-After"), "3600")
            self.assertEqual(crea.call_count, 2, "la richiesta bloccata non deve chiamare il modello")

    def test_ip_diversi_hanno_contatori_separati(self):
        with patch.object(jarvis, "LIMITE_IP_GIORNO", 1), \
             patch.object(jarvis, "LIMITE_IP_MINUTO", 100), \
             patch.object(jarvis, "crea_completamento", return_value=_risposta()) as crea:
            res1 = self.client.post("/chat", json=_payload(),
                                    headers={"X-Forwarded-For": "198.51.100.10"})
            corpo1 = res1.get_data(as_text=True)
            res2 = self.client.post("/chat", json=_payload(),
                                    headers={"X-Forwarded-For": "198.51.100.11"})
            corpo2 = res2.get_data(as_text=True)
            self.assertEqual(corpo1, "Risposta di prova")
            self.assertEqual(corpo2, "Risposta di prova")
            self.assertEqual(crea.call_count, 2)
            res3 = self.client.post("/chat", json=_payload(),
                                    headers={"X-Forwarded-For": "198.51.100.10"})
            self.assertIn("limite giornaliero", res3.get_data(as_text=True))
            self.assertEqual(crea.call_count, 2)

    def test_guide_rapide_restano_libere_oltre_il_limite(self):
        with patch.object(jarvis, "LIMITE_IP_GIORNO", 1), \
             patch.object(jarvis, "LIMITE_IP_MINUTO", 100), \
             patch.object(jarvis, "crea_completamento", return_value=_risposta()) as crea:
            res = self.client.post("/chat", json=_payload("Che cosa è un buco nero?"))
            self.assertEqual(res.get_data(as_text=True), "Risposta di prova")
            # Oltre il tetto: saluto, "come sta" e data rispondono subito,
            # senza modello e senza messaggio di limite.
            for domanda, atteso in (("ciao", "Come posso aiutarla?"),
                                    ("come sta", "Sto bene, grazie"),
                                    ("Che giorno è oggi?", None)):
                res = self.client.post("/chat", json=_payload(domanda, appunti=""))
                self.assertEqual(res.status_code, 200, domanda)
                corpo = res.get_data(as_text=True)
                self.assertNotIn("limite giornaliero", corpo)
                if atteso:
                    self.assertIn(atteso, corpo)
            self.assertEqual(crea.call_count, 1, "le guide rapide non chiamano il modello")

    def test_password_valida_non_viene_limitata(self):
        with patch.object(jarvis, "APP_PASSWORD", "segreto-di-prova"), \
             patch.object(jarvis, "LIMITE_IP_GIORNO", 1), \
             patch.object(jarvis, "LIMITE_IP_MINUTO", 100), \
             patch.object(jarvis, "crea_completamento", return_value=_risposta()) as crea:
            for _ in range(3):
                res = self.client.post("/chat", json=_payload(password="segreto-di-prova"))
                corpo = res.get_data(as_text=True)
                self.assertEqual(corpo, "Risposta di prova")
            self.assertEqual(crea.call_count, 3)

    def test_estrazione_ip_dietro_proxy_render(self):
        # Render aggiunge l'IP reale in coda a X-Forwarded-For: vince l'ultima
        # voce valida, cosi un valore scritto dal client non falsifica la chiave.
        chiave = jarvis._estrazione_chiave_ip(
            "203.0.113.9, 198.51.100.23", "", "192.0.2.1")
        self.assertEqual(chiave, "198.51.100.23")
        # XFF interamente invalido: si ripiega su X-Real-IP, poi su remote_addr.
        self.assertEqual(
            jarvis._estrazione_chiave_ip("non-un-ip", "198.51.100.7", "192.0.2.1"),
            "198.51.100.7")
        self.assertEqual(
            jarvis._estrazione_chiave_ip("", "", "192.0.2.44"), "192.0.2.44")
        self.assertEqual(jarvis._estrazione_chiave_ip("", "", ""), "sconosciuto")
        # IPv6 raggruppato per /64: due indirizzi della stessa rete condividono il tetto.
        self.assertEqual(jarvis._chiave_ip("2001:db8:abcd:12::1"),
                         jarvis._chiave_ip("2001:db8:abcd:12:ffff::99"))
        self.assertNotEqual(jarvis._chiave_ip("2001:db8:abcd:12::1"),
                            jarvis._chiave_ip("2001:db8:abcd:13::1"))

    def test_finestra_al_minuto_e_rientro_dopo_un_minuto(self):
        with patch.object(jarvis, "LIMITE_IP_GIORNO", 100), \
             patch.object(jarvis, "LIMITE_IP_MINUTO", 2):
            ok1, _ = jarvis._limite_ip_consentito("198.51.100.50", adesso=1000.0)
            ok2, _ = jarvis._limite_ip_consentito("198.51.100.50", adesso=1005.0)
            ok3, motivo = jarvis._limite_ip_consentito("198.51.100.50", adesso=1010.0)
            ok4, _ = jarvis._limite_ip_consentito("198.51.100.50", adesso=1065.0)
            self.assertTrue(ok1)
            self.assertTrue(ok2)
            self.assertFalse(ok3)
            self.assertEqual(motivo, "minuto")
            self.assertTrue(ok4, "dopo un minuto la raffica rientra")
            # La richiesta bloccata non e stata registrata: il conteggio resta 3.
            self.assertEqual(len(jarvis._conteggi_ip["198.51.100.50"]), 3)

    def test_messaggio_limite_in_inglese(self):
        messaggio = jarvis._messaggio_limite_ip("en", "giorno")
        self.assertIn("guest limit", messaggio)
        self.assertNotIn("Mi scusi", messaggio)


if __name__ == "__main__":
    unittest.main()
