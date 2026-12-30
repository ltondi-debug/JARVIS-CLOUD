import pathlib
import unittest


TEMPLATE = pathlib.Path(__file__).resolve().parents[1] / "templates" / "index.html"


class OrganizzaEmailTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = TEMPLATE.read_text(encoding="utf-8")

    def test_bottone_e_pannello_presenti(self):
        self.assertIn('id="organizzaEmail"', self.html)
        self.assertIn("Organizza le mie email", self.html)
        self.assertIn('id="propostaOrganizza"', self.html)

    def test_proposta_per_categorie_con_conferma(self):
        for nome in ("Importanti", "Scuola", "Ordini", "Promozioni"):
            self.assertIn('nome: "' + nome + '"', self.html)
        self.assertIn("function organizzaEmail()", self.html)
        self.assertIn("function applicaCategoria(", self.html)
        self.assertIn("window.confirm(", self.html.split("function applicaCategoria(")[1].split("function organizzaEmail()")[0])
        self.assertIn("Non cancello e non archivio niente", self.html)

    def test_organizzazione_non_cancella_ne_archivia(self):
        blocco = self.html.split("async function applicaCategoria(")[1].split("function organizzaEmail()")[0]
        self.assertIn('"/modify"', blocco)
        self.assertNotIn("/trash", blocco)
        self.assertNotIn('"INBOX"', blocco)

    def test_apertura_email_mostra_caricamento_e_testo(self):
        blocco = self.html.split("async function apriEmail(")[1].split("function chiediModello(")[0]
        self.assertIn("Sto aprendo l'email…", blocco)
        self.assertIn('?format=full', blocco)
        self.assertIn("testoEmail(m)", blocco)
        self.assertIn("Non riesco a leggere il testo di questa email", blocco)
        self.assertIn("Non sono riuscito ad aprire questa email", blocco)

    def test_lista_decodifica_intestazioni_e_ripristina_scroll(self):
        self.assertIn("function decodificaIntestazione(", self.html)
        self.assertIn("intestazioneEmailDecodificata(m, \"from\")", self.html)
        self.assertIn("dataset.scrollLista", self.html)
        self.assertIn("#emailTesto.caricamento", self.html)

    def test_etichette_personalizzate_vengono_risolte_o_create(self):
        self.assertIn("async function idEtichetta(", self.html)
        self.assertIn('gmail("labels")', self.html)
        self.assertIn("addLabelIds: [idCategoria]", self.html)

    def test_rework_struttura_lista_dettaglio_e_stato(self):
        self.assertIn('id="statoPosta"', self.html)
        self.assertIn('id="emailCategoria"', self.html)
        self.assertIn("posta-toolbar", self.html)
        self.assertIn("email-card", self.html)
        self.assertIn("email-anteprima", self.html)
        self.assertIn("badge-email", self.html)
        self.assertIn("function aggiornaStatoPosta()", self.html)
        self.assertIn("Categoria proposta:", self.html)
        self.assertIn("non applicata: usa Organizza le mie email nella lista", self.html)

    def test_organizza_tutto_in_fondo_con_conferma_unica(self):
        self.assertIn("async function organizzaTutto(", self.html)
        self.assertIn("Organizza tutto", self.html)
        blocco = self.html.split("async function organizzaTutto(")[1].split("function organizzaEmail()")[0]
        self.assertEqual(blocco.count("window.confirm("), 1)
        self.assertIn("Saltate perché vuote", blocco)
        self.assertIn("non cancello, non archivio", blocco)
        self.assertIn('"/modify"', blocco)
        self.assertNotIn("/trash", blocco)
        self.assertNotIn('"INBOX"', blocco)
        pannello = self.html.split("function organizzaEmail()")[1].split("function usaEmail(")[0]
        self.assertLess(pannello.index('pulsante("Applica "'), pannello.index('pulsante("✅ Organizza tutto"'))
        self.assertLess(pannello.index('pulsante("✅ Organizza tutto"'), pannello.index("Chiudi proposta"))

    def test_gmail_modifica_richiede_permesso_e_verifica_in_gmail(self):
        self.assertIn("async function assicuraGmailModifica(", self.html)
        self.assertIn('prompt: "consent"', self.html)
        self.assertIn("scopeModifica", self.html)
        self.assertIn("async function verificaEtichettaInGmail(", self.html)
        self.assertIn("verificato in Gmail", self.html)
        self.assertIn("Ricollega Gmail con il permesso di modifica", self.html)
        for nome in ("async function applicaCategoria(", "async function organizzaTutto("):
            blocco = self.html.split(nome)[1].split("function organizzaEmail()")[0]
            self.assertIn("assicuraGmailModifica()", blocco)
            self.assertIn("verificaEtichettaInGmail(m, idCategoria)", blocco)
            self.assertIn("(risposta.labelIds || []).includes(idCategoria)", blocco)


if __name__ == "__main__":
    unittest.main()
