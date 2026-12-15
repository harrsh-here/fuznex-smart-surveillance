import os
import unittest
from unittest.mock import patch

from camera.config import get_camera_url


class CameraConfigTests(unittest.TestCase):

    def test_valid_camera_url(self):
        url = "http://192.0.2.10:8080/video"

        with patch.dict(os.environ, {"CAMERA_URL": url}):
            self.assertEqual(get_camera_url(), url)

    def test_missing_camera_url(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                get_camera_url()

    def test_empty_camera_url(self):
        with patch.dict(os.environ, {"CAMERA_URL": ""}):
            with self.assertRaises(ValueError):
                get_camera_url()

    def test_placeholder_camera_url(self):
        url = "http://YOUR_CAMERA_IP:8080/video"

        with patch.dict(os.environ, {"CAMERA_URL": url}):
            with self.assertRaises(ValueError):
                get_camera_url()

    def test_camera_url_with_whitespace(self):
        url = "http://192.0.2.10:8080/video"

        with patch.dict(os.environ, {"CAMERA_URL": f"  {url}  "}):
            self.assertEqual(get_camera_url(), url)


if __name__ == "__main__":
    unittest.main()