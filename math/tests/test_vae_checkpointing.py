import json
import unittest
from functools import partial
from pathlib import Path

from vae.autoencoder_kl import AutoencoderKL


class VAECheckpointingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = Path(__file__).resolve().parents[1] / "vae" / "VAE.json"
        with config_path.open(encoding="utf-8") as handle:
            cls.model = AutoencoderKL.from_config(json.load(handle))

    def test_diffusers_checkpointing_apis(self):
        self.model.enable_gradient_checkpointing()
        self.assertTrue(self.model.encoder.gradient_checkpointing)
        self.assertTrue(self.model.decoder.gradient_checkpointing)
        self.model.disable_gradient_checkpointing()
        self.assertFalse(self.model.encoder.gradient_checkpointing)
        self.assertFalse(self.model.decoder.gradient_checkpointing)

        self.model.apply(partial(self.model._set_gradient_checkpointing, value=True))
        self.assertTrue(self.model.encoder.gradient_checkpointing)
        self.assertTrue(self.model.decoder.gradient_checkpointing)
        self.model.apply(partial(self.model._set_gradient_checkpointing, value=False))
        self.assertFalse(self.model.encoder.gradient_checkpointing)
        self.assertFalse(self.model.decoder.gradient_checkpointing)


if __name__ == "__main__":
    unittest.main()
