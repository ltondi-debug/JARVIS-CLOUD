import os
import unittest
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class GuideRapideTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._reset_limiti_ip()

    def test_risposta_rapida_moto_non_parte(self):
        guida = jarvis._risposta_rapida("La moto non parte, cosa controllo?")
        self.assertIsNotNone(guida)
        self.assertIn("Batteria", guida)
        self.assertIn("Fusibili", guida)
        self.assertIn("non ha consumato quota", guida)

    def test_risposta_rapida_batteria_moto(self):
        guida = jarvis._risposta_rapida("La batteria della moto è scarica?")
        self.assertIsNotNone(guida)
        self.assertIn("batteria", guida.lower())

    def test_risposta_rapida_schermo_blu(self):
        guida = jarvis._risposta_rapida("Il PC fa schermo blu, cosa faccio?")
        self.assertIsNotNone(guida)
        self.assertIn("codice", guida.lower())

    def test_risposta_rapida_programma_non_si_apre(self):
        guida = jarvis._risposta_rapida("Un programma non si apre più")
        self.assertIsNotNone(guida)
        self.assertIn("amministratore", guida.lower())

    def test_domanda_generica_non_ha_guida_rapida(self):
        self.assertIsNone(jarvis._risposta_rapida("Dimmi una barzelletta"))

    def test_saluto_breve_risposta_immediata_senza_modello(self):
        # 'ciao' puro: risposta rapida server-side, nessuna chiamata modello.
        for testo in ("ciao", "Ciao!", "ciao JARVIS", "salve"):
            risposta = jarvis._risposta_rapida(testo)
            self.assertIsNotNone(risposta, testo)
            self.assertIn("Come posso aiutarla?", risposta)
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'ciao'}],
                'modello': 'openrouter/free', 'appunti': ''
            })
        self.assertEqual(res.status_code, 200)
        self.assertIn('Come posso aiutarla?', res.get_data(as_text=True))
        crea.assert_not_called()
        # Saluto + domanda vera: deve passare al modello, non alla scorciatoia.
        self.assertIsNone(jarvis._risposta_rapida("ciao, come si fa a guadagnare dalle app?"))

    def test_spiegazione_non_usa_guida_rapida(self):
        # Le domande di spiegazione devono passare al modello (livello superiori/medie).
        self.assertIsNone(jarvis._risposta_rapida(
            "Spiegami a livello superiori come funziona l'alternatore di una moto e come capisco se e guasto"))
        self.assertIsNone(jarvis._risposta_rapida("Come funziona la batteria di una moto?"))
        self.assertIsNone(jarvis._risposta_rapida("Che differenza c'e tra schermo blu e schermo nero?"))

    def test_come_sta_puro_risposta_immediata_senza_modello(self):
        # "come sta" puro: risposta rapida da maggiordomo, nessuna chiamata modello.
        for testo in ("come sta", "Come sta?", "come stai JARVIS", "come va"):
            risposta = jarvis._risposta_rapida(testo)
            self.assertIsNotNone(risposta, testo)
            self.assertIn("Sto bene, grazie", risposta)
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'come sta'}],
                'modello': 'openrouter/free', 'appunti': ''
            })
        self.assertEqual(res.status_code, 200)
        corpo = res.get_data(as_text=True)
        self.assertIn('Sto bene, grazie', corpo)
        self.assertNotIn('Errore API', corpo)
        crea.assert_not_called()
        # Con un oggetto ("come sta la moto?") NON deve intercettare: passa al modello.
        self.assertIsNone(jarvis._risposta_rapida("come sta la moto?"))
        self.assertIsNone(jarvis._risposta_rapida("Come sta il PC?"))

    def test_errore_riserva_vuota_in_chat_senza_errore_api(self):
        # Anche se la riserva risponde vuota, in chat arriva un messaggio
        # gentile, mai "Errore API: Il modello di riserva non ha restituito testo".
        with patch.object(jarvis, 'crea_completamento',
                           side_effect=RuntimeError("Il modello di riserva non ha restituito testo. Riprova tra poco.")):
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'Spiegami Python in modo lungo'}],
                'modello': 'openai/gpt-oss-20b',
            })
        self.assertEqual(res.status_code, 200)
        corpo = res.get_data(as_text=True)
        self.assertIn('Mi scusi, signore', corpo)
        self.assertNotIn('Errore API', corpo)
        self.assertNotIn('modello di riserva', corpo)

    def test_guida_rapida_non_chiama_il_modello(self):
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'La moto non parte, cosa controllo?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
        self.assertEqual(res.status_code, 200)
        self.assertIn('Batteria', res.get_data(as_text=True))
        crea.assert_not_called()

    def test_errore_specifico_non_coperto_passa_al_traduttore(self):
        # Un codice diverso da quelli coperti non deve essere intercettato da una guida generica:
        # deve restare None, cosi in chat() parte l'istruzione traduttore errori.
        self.assertIsNone(jarvis._risposta_rapida(
            "Mi è comparso un errore 0xDEADBEEF, cosa significa?"))
        self.assertIn('TRADUTTORE ERRORI PC', jarvis._istruzione_speciale(
            "Mi è comparso un errore 0xDEADBEEF, cosa significa?"))

    def test_inaccessible_boot_device_riconosce_codice_e_nome(self):
        casi = (
            "Errore PC 0x0000007B: quale controllo sicuro posso fare per primo?",
            "Errore PC INACCESSIBLE_BOOT_DEVICE: quale controllo sicuro posso fare per primo?",
        )
        for domanda in casi:
            guida = jarvis._risposta_rapida(domanda)
            self.assertIsNotNone(guida)
            self.assertIn("INACCESSIBLE_BOOT_DEVICE", guida)
            self.assertIn("Primo controllo", guida)
            self.assertIn("Non cambiare l'ordine di avvio nel BIOS", guida)

    def test_inaccessible_boot_device_teorico_non_intercettato(self):
        self.assertIsNone(jarvis._risposta_rapida(
            "Che cosa significa il termine INACCESSIBLE_BOOT_DEVICE in teoria?"))

    def test_con_immagine_la_guida_rapida_non_interviene(self):
        with patch.object(jarvis, 'crea_completamento', return_value=None):
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'La moto non parte'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': '',
                'immagine': 'data:image/jpeg;base64,finto'
            })
        # Con un'immagine il percorso normale deve partire (non la guida fissa):
        # la risposta non deve essere la guida moto.
        self.assertNotIn('non ha consumato quota', res.get_data(as_text=True))

    def test_conto_alla_rovescia_inizio_2027(self):
        # Il 30 dicembre 2026 all'inizio del 2027 mancano 2 giorni di calendario.
        from datetime import datetime
        adesso = datetime.fromisoformat('2026-12-30T21:00:00+01:00')
        testo = jarvis._testo_data_ora(
            "Quanti giorni mancano all'inizio del 2027?", adesso=adesso)
        self.assertIsNotNone(testo)
        self.assertIn('2 giorni', testo)
        self.assertIn("l'inizio del 2027", testo)
        self.assertNotIn('continua', testo.lower())
        # Il 31 dicembre ne manca 1: il conto e dinamico, non e un testo fisso.
        adesso2 = datetime.fromisoformat('2026-12-31T10:00:00+01:00')
        testo2 = jarvis._testo_data_ora(
            "Quanti giorni mancano all'inizio del 2027?", adesso=adesso2)
        self.assertIn('1 giorno', testo2)
        self.assertNotIn('2 giorni', testo2)

    def test_data_e_ora_oggi(self):
        from datetime import datetime
        adesso = datetime.fromisoformat('2026-12-30T21:05:00+01:00')
        oggi = jarvis._testo_data_ora('Che giorno è oggi?', adesso=adesso)
        self.assertIn('30 dicembre 2026', oggi)
        ora = jarvis._testo_data_ora('Che ora è?', adesso=adesso)
        self.assertIn('21:05', ora)
        domani = jarvis._testo_data_ora('Che giorno è domani?', adesso=adesso)
        self.assertIn('31 dicembre 2026', domani)

    def test_conto_alla_rovescia_non_chiama_il_modello(self):
        from datetime import datetime, timedelta, timezone
        # Fisso la data del server al 30/12/2026 per il test, cosi il risultato
        # atteso resta 2 giorni anche quando la suite gira in un altro giorno.
        con_roma = datetime(2026, 12, 30, 21, 0, tzinfo=jarvis.ZoneInfo('Europe/Rome')) if jarvis.ZoneInfo else datetime(2026, 12, 30, 21, 0, tzinfo=timezone.utc)
        with patch.object(jarvis, '_ora_roma', return_value=con_roma), \
                patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': "Quanti giorni mancano all'inizio del 2027?"}],
                'modello': 'openai/gpt-oss-20b', 'appunti': '', 'lingua': 'it'
            })
        self.assertEqual(res.status_code, 200)
        testo = res.get_data(as_text=True)
        self.assertIn('2 giorni', testo)
        self.assertNotIn('continua', testo.lower())
        crea.assert_not_called()

    def test_data_spiegazione_non_intercettata(self):
        self.assertIsNone(jarvis._risposta_rapida(
            "Spiegami come si calcolano i giorni che mancano a una data"))


if __name__ == '__main__':
    unittest.main()
