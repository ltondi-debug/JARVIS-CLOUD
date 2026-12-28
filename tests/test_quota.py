import os
import unittest

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis


class QuotaRimossaTest(unittest.TestCase):
    def setUp(self):
        self.client = jarvis.app.test_client()

    def test_endpoint_quota_non_esiste_piu(self):
        # Il contatore interno e stato rimosso: era solo una stima che si
        # azzerava ai riavvii. Il limite vero e quello gratuito di OpenRouter.
        res = self.client.get('/api/quota')
        self.assertEqual(res.status_code, 404)


if __name__ == '__main__':
    unittest.main()
