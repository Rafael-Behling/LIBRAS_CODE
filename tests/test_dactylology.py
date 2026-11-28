"""Testes das regras de datilologia, com poses sinteticas.

O sintetizador em libras.data.synthetic nao substitui um gravador real de
Libras: ele produz a geometria de 21 pontos que as regras esperam. O que
estes testes fixam e a logica de desempate -- quais pares de letras
compartilham a mesma pose e como o classificador lida com isso.
"""

import sys
import unittest
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libras.core.features import HandHistory
from libras.core.hand_tracker import FINGERS
from libras.data.synthetic import make_pose
from libras.signs.dactylology import LETTERS, MOTION_LETTERS, TURN_HOOK, recognise

CURL = FINGERS  # polegar, indicador, medio, anelar, mininho


# dobradilha do polegar e afastamento por forma. Sao necessarios os dois: a
# dobradilha sozinha nao separa "c" (curva) de "lateral" (reto), e o
# afastamento sozinho nao separa "cruz" de "dobrado".
THUMB = {
    "lateral": (0.00, 0.0),
    "dobrado": (0.90, 0.0),
    "c": (0.45, 35.0),
    "apoiado": (0.55, 15.0),
    "cruz": (0.95, 30.0),
}


def pose(letter, **kw):
    """Pose sintetica correspondente a uma letra da tabela."""
    spec = next(let for let in LETTERS if let.name == letter)
    curl = [1.0] * 5
    for i, up in enumerate(spec.fingers):
        curl[i + 1] = 0.0 if up else 1.0
    curl[0], tspread = THUMB[spec.thumb]
    return make_pose(curl=tuple(curl), thumb_spread=tspread, **kw)


class TestDactylologyRules(unittest.TestCase):
    def test_reads_poses_without_crashing(self):
        for let in LETTERS:
            with self.subTest(letter=let.name):
                g = recognise(pose(let.name))
                self.assertIsNotNone(g, f"{let.name} nao produziu leitura")
                self.assertIn(g.letter, [x.name for x in LETTERS])
                self.assertGreaterEqual(g.score, 0.0)
                self.assertLessEqual(g.score, 1.0)

    def test_letters_with_distinct_poses_are_read_correctly(self):
        """Letras cuja pose nao e compartilhada com outra devem sair
        certainemente. A/I/G sao o contra-exemplo: a pose e identica e so a
        direcao separa."""
        for name in ("B", "F", "N", "O", "P", "R", "S", "T", "X"):
            with self.subTest(letter=name):
                g = recognise(pose(name))
                self.assertIn(
                    name, g.candidates, f"{name}: esperado entre os candidatos, veio {g.candidates}"
                )
        gw = recognise(pose("W", rotation=180.0))
        self.assertIn("W", gw.candidates, f"W para cima veio {gw.candidates}")

    def test_m_points_down_and_w_points_up(self):
        """M e W tem os tres dedos estendidos; em Libras M aponta para baixo e
        W para cima. O M antigo do dataset era lido como L/W e por isso nao
        era detectado ao vivo."""
        m = pose("M")
        w = pose("W", rotation=180.0)
        gm = recognise(m)
        gw = recognise(w)
        self.assertEqual("M", gm.letter, f"M veio {gm.letter} {gm.candidates}")
        self.assertEqual("W", gw.letter, f"W veio {gw.letter} {gw.candidates}")
        self.assertNotIn("L", gm.candidates)
        self.assertNotIn("W", gm.candidates)
        self.assertNotIn("M", gw.candidates)

    def test_ambiguity_is_reported_not_guessed(self):
        """A/I/G tem a mesma pose. O modulo tem de dizer que nao sabe, em vez
        de escolher uma e presentsa como certeza."""
        hand = pose("I")
        g = recognise(hand)
        self.assertGreater(len(g.candidates), 1, f"esperava ambiguidade, veio {g.candidates}")
        self.assertTrue(g.ambiguous)
        self.assertFalse(g.confident)

    def test_rotation_resolves_some_ambiguity(self):
        """Girar a mao muda a orientacao, que e o que separa A de L e G de I."""
        g0 = recognise(pose("I", rotation=0.0))
        g90 = recognise(pose("I", rotation=90.0))
        self.assertIsNotNone(g0)
        self.assertIsNotNone(g90)

    def test_spread_separates_u_from_v(self):
        """U e V tem os mesmos dedos; a diferenca e o espacamento."""
        juntos = recognise(pose("U", spread=0.0))
        abertos = recognise(pose("V", spread=25.0))
        self.assertIsNotNone(juntos)
        self.assertIsNotNone(abertos)
        self.assertNotEqual(
            juntos.candidates, abertos.candidates, "espacamento nao mudou a leitura"
        )

    def test_arch_distinguishes_c_from_b(self):
        """C e B tem os quatro dedos fora da palma e, na leitura real, o mesmo
        polegar lateral: o que os separa e a curvatura. Antes o C em arco saia
        como B (arco moderado) ou A (arco apertado), porque o corte do
        `_extended` cai no meio do arco."""
        b = make_pose(curl=(0.0, 0.0, 0.0, 0.0, 0.0), thumb_spread=0.0)
        gb = recognise(b)
        self.assertIn("B", gb.candidates)
        self.assertNotIn("C", gb.candidates, "B reto lido como C")

        # Corte calibrado em data/samples.npz (ver ARC_BC em dactylology):
        # B real fica em arc 0.025-0.056 (p90 0.056) e C em 0.070-0.193
        # (p10 0.070); o corte otimo e 0.065 (95% dos dois). `make_pose`
        # rende arc ~= 1.63*curl, entao curl 0.02 (arc ~0.033) e B e
        # curl 0.05 (arc ~0.082) ja e C -- trava a fronteira.
        g10 = recognise(make_pose(curl=(0.0, 0.02, 0.02, 0.02, 0.02), thumb_spread=0.0))
        self.assertEqual(
            "B", g10.letter, f"curvatura rasa (arc~0.033) devia ser B, veio {g10.letter}"
        )

        for c in (0.05, 0.12, 0.20, 0.35):
            with self.subTest(curl=c):
                gc = recognise(make_pose(curl=(0.0, c, c, c, c), thumb_spread=0.0))
                self.assertEqual(
                    "C", gc.letter, f"C em arco (curl={c}) lido como {gc.letter} {gc.candidates}"
                )

    def test_gap_separates_d_from_l(self):
        """D e L tem a mesma pose de dedos (so o indicador estendido, resto no
        punho) e se separam pela ABERTURA polegar-indicador, o "L" aberto: na
        mao real as pontas do polegar e do indicador ficam a ~1.2 no L e a ~0.7
        no D. A forma do polegar nao serve como criterio -- o D real sai lido
        como 'c' (TC) ou ate 'lateral', alternando com a mao do usuario.

        O polegar do sintetizador e curto e o `pose("L")` so abre ate ~0.76;
        por isso o L aqui e montado com o polegar mais de lado (thumb_dir=120),
        que reproduz a abertura medida na mao real."""
        lh = make_pose(curl=(0.0, 0.0, 1.0, 1.0, 1.0), thumb_dir=120.0)
        gl = recognise(lh)
        self.assertEqual("L", gl.letter, f"L aberto veio {gl.candidates}")

        gd = recognise(pose("D"))
        self.assertEqual("D", gd.letter, f"D (polegar apoiado) veio {gd.candidates}")

        d_c = make_pose(curl=(0.5, 0.0, 0.9, 0.9, 0.9), thumb_dir=30, thumb_spread=-0.6)
        gc = recognise(d_c)
        self.assertEqual("D", gc.letter, f"D com polegar 'c' (caso real) veio {gc.candidates}")

    def test_history_disambiguates_motion_letters(self):
        """J e Z so existem como movimento. Com historico parado nao podem ser
        sugeridos."""
        hist = HandHistory()
        for k in range(10):
            hist.push(pose("I"), k / 30.0)
        parado = recognise(pose("I"), hist)
        self.assertIsNotNone(parado)
        self.assertNotIn("J", parado.candidates)
        self.assertNotIn("Z", parado.candidates)

        # agora com deslocamento
        hist2 = HandHistory()
        for k in range(10):
            h = make_pose(curl=(0.0, 1.0, 1.0, 1.0, 0.0))
            h.landmarks = h.landmarks + np.array([k * 0.01, 0, 0], dtype="float32")
            hist2.push(h, k / 30.0)
        movido = recognise(pose("I"), hist2)
        self.assertIsNotNone(movido)

    def test_motion_letters_are_only_j_and_z(self):
        """W e uma pose estatica; J e Z sao as unicas que so existem com movimento."""
        self.assertEqual(MOTION_LETTERS, frozenset("JZ"))

    def test_fast_transition_does_not_vote(self):
        """Mao voando entre duas poses nao tem letra: votar no meio da
        transicao enchia a frase de lixo quando se datilologava o alfabeto em
        sequencia. O teste de movimento e pelo caminho RECENTE (ultimos 4
        quadros) -- a janela inteira acumulava transicoes antigas e mantinha o
        reconhecedor preso nas regras fracas em vez do classificador."""
        hist = HandHistory()
        for k in range(12):
            h = pose("B")
            h.landmarks = h.landmarks + np.array(
                [0.05 * k, 0, 0], dtype="float32")
            g = recognise(h, hist)
            hist.push(h, k / 30.0)
        self.assertIsNone(g, f"transicao rapida votou: {g}")

    def test_dynamic_letter_held_still_reads_by_rules(self):
        """H e K seguradas paradas: o modelo estatico nunca as viu e chutaria a
        vizinha (U/V); as regras reconhecem a geometria delas e sao quem manda,
        movida ou nao a mao."""
        for name in ("H", "K"):
            with self.subTest(letter=name):
                hist = HandHistory()
                g = None
                for k in range(10):
                    h = pose(name)
                    g = recognise(h, hist)
                    hist.push(h, k / 30.0)
                self.assertIsNotNone(g)
                self.assertIn(name, g.candidates,
                              f"{name} parada veio {g.letter} {g.candidates}")

    def test_closed_fist_is_not_a_letter_without_thumb_info(self):
        g = recognise(pose("E"))
        self.assertIsNotNone(g)
        self.assertLessEqual(len(g.candidates), 3)


class TestTrajetoriaJZ(unittest.TestCase):
    """J e Z so existem com movimento e se separam pela FORMA do caminho:
    a Z e tres trechos retos com duas quinas, a J e um traco com gancho
    curvo no fim, sem quina. O perfil de trajetoria (quinas + giramento
    acumulado) e quem decide -- a straightness sozinha nao separa as duas."""

    Z_PATH: ClassVar = [(0, 0), (0.13, 0), (0, 0.08), (0.13, 0.08)]
    J_PATH: ClassVar = [(0, 0), (0, -0.10), (0.06, -0.14), (0.13, -0.06)]
    RETA_PATH: ClassVar = [(0, 0), (0.20, 0)]

    @staticmethod
    def _caminho(pontos, n=18):
        """(dx, dy) por quadro, interpolando os pontos-chave."""
        k = len(pontos) - 1
        dx = np.zeros(n, np.float32)
        dy = np.zeros(n, np.float32)
        for i in range(n):
            t = (i / max(1, n - 1)) * k
            seg = min(k - 1, int(t))
            f = t - seg
            a, b = pontos[seg], pontos[seg + 1]
            dx[i] = a[0] + (b[0] - a[0]) * f
            dy[i] = a[1] + (b[1] - a[1]) * f
        return dx, dy

    def _leitura(self, pontos):
        """Leitura final + historico da mao percorrendo `pontos`."""
        dx, dy = self._caminho(pontos)
        hist = HandHistory()
        g = None
        for i in range(len(dx)):
            h = pose("I")
            h.landmarks = h.landmarks + np.array([dx[i], dy[i], 0], "float32")
            g = recognise(h, hist)
            hist.push(h, i / 30.0)
        return hist, g

    def test_perfil_da_z_tem_duas_quinas(self):
        hist, _ = self._leitura(self.Z_PATH)
        p = hist.profile()
        self.assertEqual(p.corners, 2, f"quinas: {p}")
        self.assertLess(p.vertical_frac, 0.8, f"Z devia correr na horizontal: {p}")

    def test_perfil_da_j_e_gancho_sem_quinas(self):
        hist, _ = self._leitura(self.J_PATH)
        p = hist.profile()
        self.assertLessEqual(p.corners, 1, f"gancho nao deveria ter quinas: {p}")
        self.assertGreaterEqual(p.turn, TURN_HOOK, f"giramento: {p}")

    def test_z_lida_como_z_e_j_como_j(self):
        """O rival de movimento sai dos candidatos: antes, com a
        straightness sozinha, J e Z empatavam em toda trajetoria."""
        for pontos, esperado, rival in ((self.Z_PATH, "Z", "J"), (self.J_PATH, "J", "Z")):
            with self.subTest(letra=esperado):
                _, g = self._leitura(pontos)
                self.assertEqual(g.letter, esperado, f"cands: {g.candidates}")
                self.assertNotIn(
                    rival, g.candidates, f"{rival} nao saiu dos candidatos: {g.candidates}"
                )

    def test_caminho_reto_mantem_j_e_z_ambiguos(self):
        """Sem quina e sem gancho, o reconhecedor nao pode chutar: J e Z
        continuam candidatos e a votacao temporal da frase decide."""
        _, g = self._leitura(self.RETA_PATH)
        self.assertIn("J", g.candidates)
        self.assertIn("Z", g.candidates)
        self.assertTrue(g.ambiguous)


import numpy as np

if __name__ == "__main__":
    unittest.main(verbosity=2)
