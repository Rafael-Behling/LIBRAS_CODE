"""Testes do treino do modelo temporal (--motion).

Cada rajada rende varias janelas suficientes (os ultimos 4..30 quadros), e
a divisao treino/teste e por RAJADA, nao por janela. Aqui as letras
dinamicas sao sintetizadas como poses + trajetorias conhecidas: o objetivo
e fixar o comportamento da ferramenta (contagem, rotulo, arquivo,
vazamento de treino->teste), nao medir acuracia com dados reais.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_dactylology import pose

from libras.core.features import hand_features
from libras.signs.classifier import LetterClassifier
from libras.signs.dactylology import DYNAMIC_LETTERS
from tools.train_classifier import (
    burst_windows,
    is_clean_l,
    load_features,
    load_windows,
    split_bursts,
    train_motion,
)

# trajetorias distintas por letra: deslocamento do centro em unidades de
# frame, por pontos-chave interpolados (uma H sai para a direita, uma J
# desce e ganha gancho, uma Z zigzagueia, ...)
TRAJETORIAS = {
    "H": [(0, 0), (0.14, 0), (0.20, 0.02)],
    "J": [(0, 0), (0, -0.10), (0.06, -0.14), (0.13, -0.06)],
    "Z": [(0, 0), (0.13, 0), (0, 0.08), (0.13, 0.08)],
    "K": [(0, 0), (0, -0.09), (0.04, -0.12)],
    "X": [(0, 0), (0.06, -0.05), (0.12, 0), (0.07, 0.05), (0, 0)],
    "Y": [(0, 0), (0, 0.13), (0.03, 0.17)],
}


def _trajetoria(letter, n):
    """(dx, dy) por quadro, interpolando os pontos-chave da letra."""
    pts = TRAJETORIAS[letter]
    k = len(pts) - 1
    dx = np.zeros(n, np.float32)
    dy = np.zeros(n, np.float32)
    for i in range(n):
        t = (i / max(1, n - 1)) * k
        seg = min(k - 1, int(t))
        f = t - seg
        a, b = pts[seg], pts[seg + 1]
        dx[i] = a[0] + (b[0] - a[0]) * f
        dy[i] = a[1] + (b[1] - a[1]) * f
    return dx, dy


def burst(letter, n=18):
    """Rajada sintetica: pose da letra + trajetoria, com jitter leve."""
    dx, dy = _trajetoria(letter, n)
    frames = []
    for i in range(n):
        h = pose(letter, rotation=(i % 3 - 1) * 3.0, scale=0.20)
        h.landmarks = h.landmarks + np.array([dx[i], dy[i], 0], "float32")
        frames.append((h, i / 30.0))
    return frames


def _salvar(path, bursts):
    """Rajadas -> data/samples.npz sintetico (landmarks + groups + times)."""
    lm, labels, presence, handedness, groups, times = [], [], [], [], [], []
    for g, (letter, frames) in enumerate(bursts):
        for hand, t in frames:
            lm.append(hand.landmarks[:, :3])
            labels.append(letter)
            presence.append(hand.presence)
            handedness.append(hand.handedness)
            groups.append(g)
            times.append(t)
    np.savez_compressed(
        path,
        landmarks=np.stack(lm).astype(np.float32),
        labels=np.array(labels, "U1"),
        presence=np.array(presence, np.float32),
        handedness=np.array(handedness, np.float32),
        groups=np.array(groups, np.int32),
        times=np.array(times, np.float64),
    )


def _seq_bursts(letras, por_letra=3, n=18):
    out = []
    for letter in letras:
        for _ in range(por_letra):
            out.append((letter, burst(letter, n)))
    return out


class TestLoadFeatures(unittest.TestCase):
    """O split estatico usa os grupos do dataset, nao a amostra solta."""

    def test_grupos_acompanham_as_amostras_filtradas(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            _salvar(p, [("H", burst("H", 6)), ("Z", burst("Z", 6))])
            X, y, groups = load_features(p, drop={"Z"})
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(groups), len(y))
        self.assertEqual(set(y), {"H"})
        self.assertEqual(set(groups), {0})

    def test_dataset_sem_grupos_usa_um_grupo_por_amostra(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            _salvar(p, [("H", burst("H", 6))])
            d = np.load(p, allow_pickle=False)
            np.savez_compressed(
                p,
                landmarks=d["landmarks"],
                labels=d["labels"],
                presence=d["presence"],
                handedness=d["handedness"],
            )
            X, y, groups = load_features(p, drop=set())
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(groups), len(y))
        self.assertEqual(groups, list(range(len(y))))

    def test_l_limpo_e_aumentado_e_transicoes_ficam_de_fora(self):
        """L so entra com indicador esticado; copias e sinteticas herdam o grupo."""
        l_frames = [(pose("L", rotation=(i % 3 - 1) * 3.0, scale=0.20), i / 30.0) for i in range(4)]
        w_frames = [(pose("W", rotation=(i % 3 - 1) * 3.0, scale=0.20), i / 30.0) for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            _salvar(
                p,
                [
                    ("L", l_frames),  # pose correta de L
                    ("L", w_frames),  # transicao rotulada como L: descartar
                    ("W", w_frames),  # W de verdade: manter
                ],
            )
            X, y, groups = load_features(p, drop=set(), clean_l=True, augment_l=3, synthetic_l=5)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(groups), len(y))
        self.assertEqual(y.count("W"), 4)
        self.assertEqual(y.count("L"), 4 + 4 * 3 + 5)
        l_groups = {g for g, letra in zip(groups, y, strict=True) if letra == "L"}
        self.assertEqual(l_groups, {0})
        self.assertTrue(is_clean_l(hand_features(pose("L"))))
        self.assertFalse(is_clean_l(hand_features(pose("W"))))
        self.assertFalse(is_clean_l(hand_features(pose("A"))))


class TestBurstWindows(unittest.TestCase):
    def test_contagem_de_janelas(self):
        frames = burst("H", n=40)
        janelas = burst_windows(frames, "H")
        self.assertEqual(len(janelas), 30 - 4 + 1, "uma janela por tamanho 4..30")

    def test_rajada_curta_rende_uma_poucas(self):
        for n, esperado in ((6, 3), (7, 4)):
            with self.subTest(n=n):
                self.assertEqual(len(burst_windows(burst("K", n=n), "K")), esperado)

    def test_rajada_menor_que_o_minimo_nao_rende_nada(self):
        self.assertEqual(burst_windows(burst("J", n=3), "J"), [])

    def test_janela_tem_a_duracao_pedida(self):
        frames = burst("Y", n=10)
        for k, (hist, letra) in zip(range(4, 11), burst_windows(frames, "Y"), strict=True):
            self.assertEqual(len(hist), k, f"janela de {k} quadros deveria ter {k}")
            self.assertEqual(letra, "Y")


class TestLoadWindows(unittest.TestCase):
    def test_arquivo_sem_grupos_e_recusado(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            _salvar(p, [("H", burst("H", 12))])
            d = np.load(p, allow_pickle=False)
            np.savez_compressed(
                p,
                landmarks=d["landmarks"],
                labels=d["labels"],
                presence=d["presence"],
                handedness=d["handedness"],
            )
            self.assertIsNone(load_windows(p))

    def test_quadro_degenerado_no_meio_e_pulado(self):
        frames = list(burst("Z", 12))
        # um quadro de ruido (landmarks zerados) no meio da rajada
        frames[5] = (
            frames[5][0].__class__(
                landmarks=np.zeros((21, 3), np.float32), presence=1.0, handedness=0.2
            ),
            frames[5][1],
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.npz"
            _salvar(p, [("Z", frames)])
            janelas, ids = load_windows(p)
        # 11 frames validos -> janelas de tamanho 4..11 -> 8
        self.assertEqual(len(janelas), 8, f"janelas: {[len(h) for h, _ in janelas]}")
        self.assertEqual({b for b in ids}, {0})
        for _, letra in janelas:
            self.assertEqual(letra, "Z")


class TestSplitPorRajada(unittest.TestCase):
    def _dados(self, por_letra=5, n=18):
        """Janelas + mapeamento janela -> rajada de H e Z."""
        canais, ids = [], []
        for g, (letter, frames) in enumerate(_seq_bursts(["H", "Z"], por_letra, n)):
            for janela in burst_windows(frames, letter):
                canais.append(janela)
                ids.append(g)
        X = np.array([h.vector() for h, _ in canais], np.float32)
        y = [letra for _, letra in canais]
        return X, y, ids

    def test_nenhuma_rajada_fica_em_dois_lados(self):
        X, y, ids = self._dados()
        (_, ytr), (_, yte), (itr, ite) = split_bursts(X, y, ids, frac=0.4)
        # particao exata: nada repetido, nada perdido
        self.assertEqual(set(itr) & set(ite), set())
        self.assertEqual(set(itr) | set(ite), set(range(len(y))))
        self.assertEqual(len(ytr) + len(yte), len(y))
        # e a equivalencia por rajada: a mesma rajada nunca dos dois lados
        raj_tr = {ids[i] for i in itr}
        raj_te = {ids[i] for i in ite}
        self.assertEqual(raj_tr & raj_te, set(), "rajada vazada entre treino e teste")

    def test_frac_respeita_as_letras_e_as_empilha_inteiras(self):
        X, y, ids = self._dados()
        (_, _), (_, _), (_itr, ite) = split_bursts(X, y, ids, frac=0.4)
        for letra in ("H", "Z"):
            n_rajadas = len({ids[i] for i in range(len(y)) if y[i] == letra})
            te_rajadas = {ids[i] for i in ite if y[i] == letra}
            self.assertEqual(len(te_rajadas), max(1, round(n_rajadas * 0.4)),
                             f"{letra}: esperadas 2 rajadas de teste, veio {len(te_rajadas)}")


class TestTreinoSintetico(unittest.TestCase):
    """Da coleta ao modelo: npz -> janelas -> split por rajada -> fit -> save."""

    def test_treino_e_inferencia_ponta_a_ponta(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = Path(tmp) / "samples.npz"
            _salvar(npz, _seq_bursts(sorted(DYNAMIC_LETTERS), por_letra=4))
            up = Path(tmp) / "motion.npz"
            self.assertEqual(train_motion(npz, up, iters=900, lr=0.5), 0)
            self.assertTrue(up.exists())
            d = np.load(up, allow_pickle=False)
            classes = [str(c) for c in d["classes"]]
            self.assertEqual(sorted(classes), sorted(DYNAMIC_LETTERS))

            model = LetterClassifier.load(up)
            for letra in ("Z", "J"):
                janela = burst_windows(burst(letra), letra)[-1][0]
                self.assertEqual(model.to_guess(janela.vector()).letter, letra)


if __name__ == "__main__":
    unittest.main()
