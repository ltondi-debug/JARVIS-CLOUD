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


if __name__ == "__main__":
    unittest.main()
