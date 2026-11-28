"""Testes do loop do app (ponta a ponta, sem camera) e das pecas de apoio.

O `libras.app.main` com `--source` e `--no-gui` e o mesmo loop da webcam, so
sem janela: para exercita-lo sem dependender da camera nem dos .tflite, o
`HandTracker` e substituido por um esqueleto sintetico (make_pose) estavel, e
o video e um .avi minimo feito na hora. O que se verifica: o loop consome o
video inteiro, a letra sustentada entra na frase e o programa sai com 0.

As classes de apoio (Tuning, MissLogger, Speaker) tem testes proprios aqui.
"""

import contextlib
import io
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libras import app
from libras.core.phrase import PhraseBuilder
from libras.data.synthetic import make_pose
from libras.signs.dactylology import LetterGuess


class TestAppIntegration(unittest.TestCase):
    @staticmethod
    def _video(path: Path, n=20, size=(240, 320)):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, size)
        self_ = np.full((size[1], size[0], 3), 60, np.uint8)
        for _ in range(n):
            w.write(self_)
        w.release()

    def _run(self, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.avi"
            self._video(video)
            saida = io.StringIO()
            fake = mock.MagicMock(side_effect=lambda *a, **k: _FakeTracker())
            with mock.patch.object(app, "HandTracker", fake), contextlib.redirect_stdout(saida):
                code = app.main(
                    [
                        "--source",
                        str(video),
                        "--no-gui",
                        "--classifier",
                        str(Path(tmp) / "sem_modelo.npz"),
                        *extra,
                    ]
                )
            return code, saida.getvalue()

    def test_loop_roda_e_saida_e_zero(self):
        code, saida = self._run()
        self.assertEqual(code, 0)
        self.assertIn("frase final:", saida)

    def test_letra_sustentada_entra_na_frase(self):
        code, saida = self._run()
        self.assertEqual(code, 0)
        for linha in saida.splitlines():
            if linha.startswith("frase final:"):
                frase = linha.split(":", 1)[1].strip()
                self.assertEqual(frase, "B", f"frase inesperada: {frase!r}")


class _FakeTracker:
    """Tracker sintetico: sempre a mesma mao aberta (le B pelas regras)."""

    def __init__(self):
        self._pose = make_pose(curl=(0.0, 0.0, 0.0, 0.0, 0.0), thumb_spread=0.0)

    def process(self, frame):
        # Hand e imutavel na pratica; aqui devolvemos sempre o mesmo
        # esqueleto, e o app so le features dele
        return [self._pose]

    def close(self):
        pass


class TestTuning(unittest.TestCase):
    def test_sem_arquivo_usa_o_padrao(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = app.Tuning.load(Path(tmp) / "tuning.json")
        self.assertEqual(t.min_score, 0.5)
        self.assertEqual(t.vote_margin, 0.6)

    def test_arquivo_invalido_usa_o_padrao(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tuning.json"
            p.write_text("{isso nao e json")
            t = app.Tuning.load(p)
        self.assertEqual(t.min_score, 0.5)

    def test_valores_fora_da_faixa_sao_recortados(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tuning.json"
            p.write_text('{"min_score": 9.9, "vote_margin": -2.0}')
            t = app.Tuning.load(p)
        self.assertEqual(t.min_score, app.MIN_SCORE_RANGE[1])
        self.assertEqual(t.vote_margin, app.VOTE_MARGIN_RANGE[0])

    def test_save_e_load_de_volta(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = app.Tuning(min_score=0.65, vote_margin=0.75)
            t.save(Path(tmp) / "t.json")
            t2 = app.Tuning.load(Path(tmp) / "t.json")
        self.assertEqual(t2.min_score, 0.65)
        self.assertEqual(t2.vote_margin, 0.75)

    def test_valor_nao_numerico_e_ignorado_sem_descartar_o_resto(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "t.json"
            p.write_text('{"min_score": "abc", "vote_margin": 0.7}')
            t = app.Tuning.load(p)
        self.assertEqual(t.min_score, 0.5)
        self.assertEqual(t.vote_margin, 0.7)

    def test_json_que_nao_e_objeto_usa_o_padrao(self):
        for payload in ("null", "[]", '"texto"'):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / "t.json"
                    p.write_text(payload)
                    t = app.Tuning.load(p)
                self.assertEqual(t.min_score, 0.5)
                self.assertEqual(t.vote_margin, 0.6)

    def test_nan_e_infinito_nao_contaminam_o_tuning(self):
        for payload in ('{"min_score": NaN}', '{"min_score": Infinity}'):
            with self.subTest(payload=payload):
                with tempfile.TemporaryDirectory() as tmp:
                    p = Path(tmp) / "t.json"
                    p.write_text(payload)
                    t = app.Tuning.load(p)
                self.assertEqual(t.min_score, 0.5)


class TestWindowSetup(unittest.TestCase):
    """A janela e criada uma vez; o resize por quadro brigava com o usuario."""

    @staticmethod
    def _display():
        return np.zeros((480, 640, 3), np.uint8)

    def test_janela_normal_e_redimensionada_uma_vez(self):
        args = app.parse_args([])
        with (
            mock.patch.object(app.cv2, "namedWindow") as named,
            mock.patch.object(app.cv2, "resizeWindow") as resized,
        ):
            app._init_window(args, self._display())
        named.assert_called_once_with(app.WINDOW, app.cv2.WINDOW_NORMAL)
        resized.assert_called_once()

    def test_fullscreen_nao_redimensiona(self):
        args = app.parse_args(["--fullscreen"])
        with (
            mock.patch.object(app.cv2, "namedWindow") as named,
            mock.patch.object(app.cv2, "resizeWindow") as resized,
        ):
            app._init_window(args, self._display())
        named.assert_called_once_with(app.WINDOW, app.cv2.WINDOW_FULLSCREEN)
        resized.assert_not_called()

    def test_tamanho_explicito_vai_para_o_resize(self):
        args = app.parse_args(["--width", "4000", "--height", "3000"])
        with (
            mock.patch.object(app, "_fit_window", return_value=(800, 600)) as fit,
            mock.patch.object(app.cv2, "namedWindow"),
            mock.patch.object(app.cv2, "resizeWindow") as resized,
        ):
            app._init_window(args, self._display())
        fit.assert_called_once_with(4000, 3000)
        resized.assert_called_once_with(app.WINDOW, 800, 600)


class TestTuningKeys(unittest.TestCase):
    """Teclas + / - / [ / ] pelo helper, sem janela de video."""

    @staticmethod
    def _apply(key: int, tuning=None, builder=None):
        with mock.patch.object(app.Tuning, "save") as save:
            tuning = tuning if tuning is not None else app.Tuning()
            builder = builder if builder is not None else PhraseBuilder()
            hud = mock.MagicMock()
            app._apply_tuning_key(key, tuning, builder, hud)
        return tuning, builder, hud, save

    def test_mais_sobe_o_piso_e_sincroniza_o_builder(self):
        t, b, hud, save = self._apply(ord("+"))
        self.assertEqual(t.min_score, 0.55)
        self.assertEqual(b.min_score, 0.55)
        hud.notify.assert_called_once_with("piso de confianca: 0.55")
        save.assert_called_once()

    def test_colchete_baixo_a_margem_de_votos(self):
        t, b, hud, _ = self._apply(ord("["))
        self.assertEqual(t.vote_margin, 0.55)
        self.assertEqual(b.vote_margin, 0.55)
        hud.notify.assert_called_once_with("margem de votos: 0.55")

    def test_valores_fora_da_faixa_sao_recortados(self):
        top = app.Tuning(min_score=app.MIN_SCORE_RANGE[1])
        t, b, _, _ = self._apply(ord("+"), tuning=top)
        self.assertEqual(t.min_score, app.MIN_SCORE_RANGE[1])
        self.assertEqual(b.min_score, app.MIN_SCORE_RANGE[1])
        floor = app.Tuning(vote_margin=app.VOTE_MARGIN_RANGE[0])
        t2, b2, _, _ = self._apply(ord("["), tuning=floor)
        self.assertEqual(t2.vote_margin, app.VOTE_MARGIN_RANGE[0])
        self.assertEqual(b2.vote_margin, app.VOTE_MARGIN_RANGE[0])


class TestMissLogger(unittest.TestCase):
    def _leitura(self, letra="B"):
        g = LetterGuess(letter=letra, score=0.9, candidates=[letra])
        hand = make_pose(curl=(0.1, 0.1, 0.1, 0.1, 0.1), scale=0.2)
        return g, hand

    def test_reject_salva_o_rotulo_errado(self):
        """Apagar a letra rejeitada grava um dataset com a LEITURA errada.

        O rotulo no arquivo de misses e a letra com que a frase ficou (a que
        o usuario rejeita); `tools/relabel_misses.py --as` e quem corrige
        para a letra que de fato estava sendo sinalizada.
        """
        with tempfile.TemporaryDirectory() as tmp:
            log = app.MissLogger(Path(tmp) / "misses.npz")
            g, hand = self._leitura("B")
            for i in range(4):
                log.frame(g, hand, i / 30.0)
            self.assertTrue(log.aceitou("A"))  # a frase aceitou outra letra
            self.assertEqual(log.rejeitou("A"), "A")
            d = np.load(Path(tmp) / "misses.npz")
            self.assertEqual([str(x) for x in d["letters"]], ["A"] * 4)
            self.assertEqual(int(d["groups"][0]), int(d["groups"][-1]))

    def test_apagar_letra_antiga_nao_grava(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = app.MissLogger(Path(tmp) / "misses.npz")
            g, hand = self._leitura("B")
            for i in range(4):
                log.frame(g, hand, i / 30.0)
            self.assertTrue(log.aceitou("A"))
            self.assertIsNone(log.rejeitou("A L"))  # texto ja mudou: nada a gravar

    def test_sem_quadros_nada_pendente(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = app.MissLogger(Path(tmp) / "misses.npz")
            g, hand = self._leitura("B")
            log.frame(None, hand, 0.0)
            log.frame(g, None, 0.1)
            self.assertFalse(log.aceitou("B"))
            self.assertIsNone(log.rejeitou("B"))


class TestSpeaker(unittest.TestCase):
    def test_sem_sintetizador_nao_fala(self):
        with mock.patch("shutil.which", return_value=None):
            s = app.Speaker()
        self.assertFalse(s.available)
        self.assertFalse(s.say("OLA"))

    def test_texto_vazio_nao_fala(self):
        s = app.Speaker(bin_name="espeak-ng")
        self.assertFalse(s.say("  "))

    def test_fala_no_binario_de_sistema(self):
        s = app.Speaker(bin_name="espeak-teste")
        with mock.patch.object(app.subprocess, "Popen") as popen:
            self.assertTrue(s.say("OLA"))
            for _ in range(100):
                if popen.call_count:
                    break
                time.sleep(0.01)
            popen.assert_called_once()
            cmd = popen.call_args[0][0]
            self.assertEqual(cmd[:3], ["espeak-teste", "-v", "pt-br"])
            self.assertEqual(cmd[3], "OLA")

    def test_nao_sobrepor_frases(self):
        """Um discurso em curso nao empilha outro: o segundo `say` dorme."""
        s = app.Speaker(bin_name="espeak-teste")
        bloqueio = threading.Event()
        chamadas: list = []

        class _Proc:
            def wait(self, timeout=None):
                bloqueio.wait(0.5)

        def popen_falso(*args, **kwargs):
            chamadas.append(args[0])

            return _Proc()

        with mock.patch.object(app.subprocess, "Popen", side_effect=popen_falso):
            self.assertTrue(s.say("OLA"))
            self.assertTrue(s.say("MUNDO"))
            bloqueio.set()
            self.assertEqual(chamadas, [["espeak-teste", "-v", "pt-br", "OLA"]])


if __name__ == "__main__":
    unittest.main()
