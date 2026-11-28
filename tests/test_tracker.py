"""Testes do rastreador e das features.

A fixture e uma foto real com duas maos (imagem de exemplo do proprio
MediaPipe, em `tests/data/hands.jpg`): boneco desenhado nao e detectado pelo
detector de palma, entao nao da para montar o frame de teste. O que se vary
sao enquadramentos e escalas da foto inteira, que e o que o app ve de fato.
"""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libras.core.features import HandFeatures, HandHistory, MotionFeatures, hand_features
from libras.core.hand_tracker import (
    MIDDLE_MCP,
    PALM_GRID_SIZE,
    WRIST,
    HandTracker,
)
from libras.data.synthetic import make_pose

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
PHOTO = Path(__file__).resolve().parent / "data" / "hands.jpg"


def _photo():
    return cv2.imread(str(PHOTO)) if PHOTO.exists() else None


@unittest.skipUnless(_photo() is not None, "fixture tests/data/hands.jpg ausente")
class TestTracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = _photo()
        cls.tracker = HandTracker(str(MODELS), max_hands=3)

    def test_two_hands_in_a_real_photo(self):
        """O app nunca achava mao nenhuma: a presenca ficava em 0.00-0.43 porque
        o recorte nao vinha do detector de palma."""
        hands = self.tracker.process(self.img)
        self.assertEqual(len(hands), 2, f"so {len(hands)} maos")
        for h in hands:
            self.assertGreaterEqual(h.presence, 0.55, f"presenca {h.presence:.2f}")
            self.assertGreaterEqual(self.tracker._quality(h.landmarks), 0.5)

    def test_no_hands_on_empty_frames(self):
        self.tracker.reset()  # sem deteccao recente nao ha ponte
        for frame in (
            np.full((720, 960, 3), 90, np.uint8),
            np.random.default_rng(0).integers(0, 255, (720, 960, 3), dtype=np.uint8),
            self.img[0:180, 0:640],
        ):
            self.assertEqual(self.tracker.process(frame), [], "mao fantasma em frame vazio")

    def test_brief_dropout_keeps_the_hand(self):
        """O detector de palma pisca: um quadro sem deteccao nao pode derrubar a
        mao (senao a leitura reinicia). A ponte dura alguns quadros e depois
        solta, para nao virar mao fantasma."""
        self.tracker.reset()
        self.assertEqual(len(self.tracker.process(self.img)), 2)
        blank = np.full_like(self.img, 20)
        self.assertEqual(len(self.tracker.process(blank)), 2, "um quadro perdido derrubou a mao")
        for _ in range(self.tracker.max_coast):
            self.tracker.process(blank)
        self.assertEqual(self.tracker.process(blank), [], "a ponte nao soltou a mao")

    def test_detects_across_scale_flip_and_letterbox(self):
        """Escala, espelhamento e mudanca de aspecto nao podem derrubar a
        deteccao: a ROI e um retangulo justamente porque o canvas de 192 estica
        o frame, e um quadrado em px da imagem corta a mao num dos eixos."""
        cases = {
            "espelhada": cv2.flip(self.img, 1),
            "0.6x": cv2.resize(self.img, None, fx=0.6, fy=0.6),
            "1.4x": cv2.resize(self.img, None, fx=1.4, fy=1.4),
            "recorte 4:3": self.img[60:870, 40:620],
            "letterbox 1280x960": np.pad(
                self.img, ((80, 240), (0, 640), (0, 0)), constant_values=30
            ),
        }
        for name, frame in cases.items():
            with self.subTest(case=name):
                self.assertEqual(len(self.tracker.process(frame)), 2, f"falhou em {name}")

    def test_boxes_stay_hand_sized(self):
        """A track nao pode crescer ate cobrir o frame: era o modo de falha
        recorrente, com caixas de 514 px numa mao de 230 px."""
        for name, frame in (
            ("inteira", self.img),
            ("1.4x", cv2.resize(self.img, None, fx=1.4, fy=1.4)),
        ):
            h, w = frame.shape[:2]
            for hd in self.tracker.process(frame):
                side = max(hd.box[2] - hd.box[0], hd.box[3] - hd.box[1])
                self.assertLessEqual(
                    side, 0.45 * min(w, h) + 1, f"caixa grande demais em {name}: {side}"
                )
                self.assertGreater(
                    side, 0.05 * min(w, h), f"caixa pequena demais em {name}: {side}"
                )

    def test_landmarks_are_not_degenerate(self):
        """Landmarks normalizados sao 0..1; trata-los como pixels fazia a track
        encolher para 36 px."""
        for hd in self.tracker.process(self.img):
            lm = hd.landmarks
            self.assertEqual(lm.shape, (21, 3))
            self.assertTrue(np.isfinite(lm).all())
            size = np.linalg.norm(lm[WRIST, :2] - lm[MIDDLE_MCP, :2])
            self.assertGreater(size, 1e-3, "esqueleto colapsado")
            self.assertLessEqual(size, 0.6, "esqueleto absurdo")
            self.assertTrue(
                ((lm[:, :2] > -0.2) & (lm[:, :2] < 1.2)).all(), "landmark fora do quadro"
            )

    def test_single_hand_is_returned_once(self):
        """Duas palmas podem cair na mesma mao (ancoras com caixas parecidas);
        a deduplicacao por sobreposicao de landmarks tem que manter uma so."""
        hands = self.tracker.process(self.img)
        for i, a in enumerate(hands):
            for b in hands[i + 1 :]:
                self.assertLess(self.tracker._landmarks_overlap(a.landmarks, b.landmarks), 0.5)

    def test_palm_grid_constant(self):
        """A grade de ancoras foi medida no modelo, nao documentada: se mudar de
        tamanho, a deteccao de palma volta a apontar para o lugar errado."""
        self.assertEqual(PALM_GRID_SIZE, 48 * 24)
        for p in self.tracker.detect_palms(self.img):
            self.assertGreater(p.score, 0.5)
            self.assertTrue(0 < p.cx < self.img.shape[1])
            self.assertTrue(0 < p.cy < self.img.shape[0])
            self.assertGreater(p.side, 0)


@unittest.skipUnless(_photo() is not None, "fixture tests/data/hands.jpg ausente")
class TestQuality(unittest.TestCase):
    """A `presence` chega a 0.9 com landmarks degenerados, entao a plausibilidade
    do esqueleto e o que segura a frase contra letras inventadas."""

    @classmethod
    def setUpClass(cls):
        cls.img = _photo()
        cls.tracker = HandTracker(str(MODELS), max_hands=3)

    def test_real_hand_scores_well(self):
        for hd in self.tracker.process(self.img):
            self.assertGreaterEqual(self.tracker._quality(hd.landmarks), 0.5)

    def test_degenerate_skeleton_scores_zero(self):
        lm = np.zeros((21, 3), np.float32)
        self.assertEqual(self.tracker._quality(lm), 0.0)

    def test_quality_is_independent_of_frame_aspect(self):
        """As razoes sao medidas em pixels. Normalizar x por W e y por H mistura
        escalas e torna o limiar dependente do aspecto: a mesma mao dava nota 0.0
        num frame 640x960 e 0.7 num 640x640. Aqui a mao e a mesma em pixels e so
        o canvas muda, entao a nota nao pode mudar."""
        hands = self.tracker.process(self.img)
        self.assertEqual(len(hands), 2)
        px = hands[0].landmarks[:, :2] * np.array(
            [self.img.shape[1], self.img.shape[0]], np.float32
        )
        scores = []
        for h, w in ((960, 640), (640, 640), (720, 1280), (960, 1600)):
            self.tracker._frame_shape = (h, w, 3)
            lm = np.empty((21, 3), np.float32)
            lm[:, :2] = px / np.array([w, h], np.float32)
            lm[:, 2] = hands[0].landmarks[:, 2]
            scores.append(self.tracker._quality(lm))
        self.assertGreaterEqual(min(scores), 0.5, f"nota muda com o aspecto: {scores}")
        self.assertAlmostEqual(
            max(scores), min(scores), places=5, msg=f"nota varia com o aspecto: {scores}"
        )

    def test_random_landmarks_score_low(self):
        """21 pontos jogados ao acaso tem falanges proximais em direcoes
        qualquer; numa mao de verdade elas sao quase paralelas."""
        rng = np.random.default_rng(7)
        for _ in range(5):
            lm = rng.random((21, 3)).astype(np.float32)
            self.assertLess(self.tracker._quality(lm), 0.5, "landmarks aleatorios aceitos como mao")

    def test_profile_hand_scores_well(self):
        """Mao de perfil (letra C/O, vista do lado) tem largura de palma pequena
        porque a projecao encolhe -- nao e degeneracao. O ``_quality`` vetava
        esse caso com o pr < 0.45 e o app nao achava a mao ao sinalizar C."""
        # esqueleto em px num frame 640x640: dedos em arco, MCPs quase sobre o
        # eixo da mao, largura da palma ~0.2x o comprimento (indices MediaPipe)
        px = {
            0: (180, 140),
            1: (175, 175),
            2: (150, 182),
            3: (160, 205),
            4: (172, 225),  # polegar
            5: (175, 220),
            6: (172, 265),
            7: (180, 290),
            8: (192, 305),
            9: (185, 220),
            10: (182, 275),
            11: (190, 300),
            12: (202, 318),
            13: (192, 220),
            14: (188, 265),
            15: (196, 288),
            16: (206, 302),
            17: (198, 218),
            18: (195, 255),
            19: (201, 274),
            20: (209, 287),
        }
        lm = np.empty((21, 3), np.float32)
        lm[:, 0] = [px[i][0] / 640.0 for i in range(21)]
        lm[:, 1] = [px[i][1] / 640.0 for i in range(21)]
        lm[:, 2] = np.linspace(0.0, 0.1, 21, dtype=np.float32)
        self.tracker._frame_shape = (640, 640, 3)
        self.assertGreaterEqual(
            self.tracker._quality(lm), 0.5, "mao de perfil rejeitada como fantasma"
        )

    def test_L_pose_scores_well(self):
        """Na pose L o indicador fica estendido e as outras tres falanges
        proximais se dobram no MCP apontando para o lado oposto (cos medido
        -0.43 a -0.69). A checagem antiga exigia as QUATRO paralelas e zerava
        a nota de uma mao real; estes sao os landmarks de um quadro real de L
        (normalizados num frame 640x480)."""
        lm = np.array(
            [
                (0.74064, 0.59764, 0.00000),
                (0.68524, 0.55029, -0.00558),
                (0.64348, 0.51007, -0.01702),
                (0.60090, 0.48893, -0.03087),
                (0.56152, 0.47648, -0.04624),
                (0.67166, 0.41712, -0.01660),
                (0.66293, 0.37030, -0.03423),
                (0.65741, 0.33107, -0.05225),
                (0.65305, 0.29402, -0.06712),
                (0.70897, 0.40032, -0.02164),
                (0.67910, 0.44453, -0.03432),
                (0.67183, 0.48324, -0.03401),
                (0.67596, 0.49429, -0.03358),
                (0.74084, 0.41316, -0.02805),
                (0.71408, 0.47021, -0.03422),
                (0.70138, 0.49757, -0.02199),
                (0.70372, 0.49952, -0.01465),
                (0.76855, 0.43722, -0.03710),
                (0.74419, 0.48518, -0.03774),
                (0.72519, 0.51223, -0.02673),
                (0.72106, 0.51901, -0.01798),
            ],
            np.float32,
        )
        self.tracker._frame_shape = (480, 640, 3)
        self.assertGreaterEqual(
            self.tracker._quality(lm), 0.5, "pose L rejeitada como fantasma"
        )


@unittest.skipUnless(_photo() is not None, "fixture tests/data/hands.jpg ausente")
class TestFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.img = _photo()
        cls.tracker = HandTracker(str(MODELS), max_hands=3)

    def test_vector_matches_named_features(self):
        for hd in self.tracker.process(self.img):
            v = hand_features(hd).vector()
            self.assertEqual(len(v), len(HandFeatures.names()))
            self.assertTrue(np.isfinite(v).all(), "feature nao finita")

    def test_history_vector_dimension(self):
        hist = HandHistory()
        for k in range(6):
            frame = cv2.resize(self.img, None, fx=1.0 + 0.02 * k, fy=1.0 + 0.02 * k)
            hands = self.tracker.process(frame)
            if hands:
                hist.push(hands[0], k / 30.0)
        if len(hist):
            self.assertEqual(len(hist.vector()), len(HandHistory.names()))

    def test_features_are_scale_invariant(self):
        """A mesma pose em dois tamanhos de frame deve gerar o mesmo vetor --
        e o que permite ler a mao a qualquer distancia da camera."""
        vecs = []
        for scale in (1.0, 0.6):
            frame = cv2.resize(self.img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            hands = self.tracker.process(frame)
            self.assertEqual(len(hands), 2, f"nada detectado em {scale}x")
            vecs.append(hand_features(hands[0]).curl)
        self.assertEqual(len(vecs[0]), len(vecs[1]))
        self.assertLess(
            abs(float(np.subtract(vecs[0], vecs[1]).sum())), 1.0, "curl mudou demais com a escala"
        )


class TestFeatureNames(unittest.TestCase):
    """O vetor e a lista de nomes nao podem divergir (nem repetir feature)."""

    def test_motion_vector_matches_names(self):
        m = MotionFeatures(
            velocity=np.zeros(5, np.float32),
            tip_velocity=np.zeros((5, 2), np.float32),
            center_velocity=np.zeros(2, np.float32),
            acceleration=np.zeros(5, np.float32),
            spread=0.0,
            path_length=0.0,
        )
        self.assertEqual(len(m.vector()), len(MotionFeatures.names()))

    def test_history_vector_matches_names_sem_straightness_duplicada(self):
        hist = HandHistory()
        for k in range(6):
            hist.push(make_pose(curl=(0.0, 0.0, 0.0, 0.0, 0.0)), k / 30.0)
        names = HandHistory.names()
        self.assertEqual(len(hist.vector()), len(names))
        self.assertEqual(len(names), len(set(names)), "feature duplicada no vetor temporal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
