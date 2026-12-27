import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault('GROQ_API_KEY', 'test-key')
import app as jarvis

class PrivacyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {'JARVIS_STATE_DIR': self.tmp.name})
        self.env.start()
        self.client = jarvis.app.test_client()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_anonymous_cannot_read_or_write(self):
        for method in ('get', 'post'):
            res = getattr(self.client, method)('/api/state', json={'memories': [{'testo': 'private'}]} if method == 'post' else None)
            self.assertEqual(res.status_code, 401)
            self.assertEqual(res.headers.get('Cache-Control'), 'no-store')

    def test_invalid_token_denied(self):
        with patch.object(jarvis.google_id_token, 'verify_firebase_token', side_effect=ValueError('invalid')):
            for method in ('get', 'post'):
                res = getattr(self.client, method)('/api/state', headers={'Authorization': 'Bearer invalid'}, json={} if method == 'post' else None)
                self.assertEqual(res.status_code, 401)

    def test_verified_accounts_are_isolated(self):
        def verify(token, req, audience):
            if token not in ('account_a', 'account_b'):
                raise ValueError('invalid')
            return {'sub': token}
        with patch.object(jarvis.google_id_token, 'verify_firebase_token', side_effect=verify):
            a = {'Authorization': 'Bearer account_a'}
            b = {'Authorization': 'Bearer account_b'}
            data = {'memories': [{'testo': 'test account A'}], 'reminders': [{'testo': 'A'}], 'city': 'A'}
            self.assertEqual(self.client.post('/api/state', headers=a, json=data).status_code, 200)
            self.assertEqual(self.client.get('/api/state', headers=a).get_json()['memories'], data['memories'])
            self.assertEqual(self.client.get('/api/state', headers=b).get_json(), {})
            self.client.post('/api/state', headers=b, json={'memories': [{'testo': 'test account B'}]})
            self.assertEqual(self.client.get('/api/state', headers=a).get_json()['memories'], data['memories'])

    def test_diario_moto_isolato_per_account(self):
        def verify(token, req, audience):
            if token not in ('account_a', 'account_b'):
                raise ValueError('invalid')
            return {'sub': token}
        with patch.object(jarvis.google_id_token, 'verify_firebase_token', side_effect=verify):
            a = {'Authorization': 'Bearer account_a'}
            b = {'Authorization': 'Bearer account_b'}
            voce = {'id': '1', 'tipo': 'benzina', 'km': 4500, 'litri': 12, 'spesa': 20}
            self.assertEqual(self.client.post('/api/state', headers=a, json={'moto': [voce]}).status_code, 200)
            self.assertEqual(self.client.get('/api/state', headers=a).get_json()['moto'], [voce])
            self.assertEqual(self.client.get('/api/state', headers=b).get_json(), {})

    def test_weather_without_city_does_not_reveal_previous_shared_city(self):
        with patch.dict(os.environ, {'METEO_CITTA': ''}):
            res = self.client.get('/api/meteo')
            self.assertEqual(res.status_code, 400)
            self.assertIn('città', res.get_json()['errore'])

if __name__ == '__main__':
    unittest.main()
