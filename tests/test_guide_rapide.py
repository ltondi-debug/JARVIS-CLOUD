import os
import unittest
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class GuideRapideTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()
        jarvis._contatore_chiamate.update({"giorno": None, "usate": 0})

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
        self.assertIsNone(jarvis._risposta_rapida("ciao"))

    def test_spiegazione_non_usa_guida_rapida(self):
        # Le domande di spiegazione devono passare al modello (livello superiori/medie).
        self.assertIsNone(jarvis._risposta_rapida(
            "Spiegami a livello superiori come funziona l'alternatore di una moto e come capisco se e guasto"))
        self.assertIsNone(jarvis._risposta_rapida("Come funziona la batteria di una moto?"))
        self.assertIsNone(jarvis._risposta_rapida("Che differenza c'e tra schermo blu e schermo nero?"))

    def test_guida_rapida_non_chiama_il_modello_e_non_consuma_quota(self):
        with patch.object(jarvis, 'crea_completamento') as crea:
            res = self.client.post('/chat', json={
                'cronologia': [{'role': 'user', 'content': 'La moto non parte, cosa controllo?'}],
                'modello': 'openai/gpt-oss-20b', 'appunti': ''
            })
        self.assertEqual(res.status_code, 200)
        self.assertIn('Batteria', res.get_data(as_text=True))
        crea.assert_not_called()
        self.assertEqual(jarvis._contatore_chiamate['usate'], 0)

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


if __name__ == '__main__':
    unittest.main()
