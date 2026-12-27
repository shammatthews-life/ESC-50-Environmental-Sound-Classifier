import unittest

from fastapi.testclient import TestClient

from app import app


class LiveAppTests(unittest.TestCase):
    def test_health_endpoint(self) -> None:
        with TestClient(app) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_home_page_is_served(self) -> None:
        with TestClient(app) as client:
            response = client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("ESC-50 Environmental Sound Classifier", response.text)

    def test_empty_prediction_file_is_rejected(self) -> None:
        with TestClient(app) as client:
            response = client.post(
                "/predict",
                data={"model": "mfcc"},
                files={"audio": ("empty.wav", b"", "audio/wav")},
            )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
