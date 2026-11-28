"""Treina o classificador de letras a partir de `data/samples.npz`.

Uso:
    python tools/train_classifier.py
    python tools/train_classifier.py --samples data/samples.npz \
        --out models/dactylology_clf.npz
    python tools/train_classifier.py --motion   # modelo temporal (H,J,K,X,Y,Z)

O dataset guarda landmarks; aqui eles viram `HandFeatures.vector()` e
alimentam a regressao softmax de `libras.signs.classifier`. No modo estatico
(padrao) as 6 letras dinamicas (H, J, K, X, Y, Z) ficam de fora -- o movimento
nao aparece num quadro so; elas seguem pelas regras com historico. No modo
`--motion` o treino usa `HandHistory.vector()` sobre as sequencias do dataset
(grupos do `tools/collect_samples.py`) e salva
`models/dactylology_motion_clf.npz`, que cobre as dinamicas.

Um detalhe do `--motion` que importa: cada rajada rende VARIAS janelas
suficientes (os ultimos 4..30 quadros), e nao um vetor so do fim da rajada.
No app o modelo temporal ve a qualquer momento o vencedor da janela
deslizante (até 30 quadros), nao o quadro final do gesto; treinar so com o
fim criaria um modelo que so reconhece letra quando o movimento ja acabou.
As janelas da mesma rajada sao quase duplicatas, entao o teste segura
RAJADAS inteiras de cada letra (e nao janelas soltas), senao a acuracia
vazaria treino->teste.

A avaliacao segura 20% das RAJADAS de CADA letra para teste -- quadros da
mesma rajada sao quase duplicatas e vazariam treino->teste -- e imprime a
acuracia e as confusoes mais comuns (onde o modelo troca A por B).

O treino estatico tem aumentos opcionais. `--augment` copia cada amostra
com ruido nos landmarks, simulando o jitter do tracker ao vivo. Para
L, o dataset costuma guardar quadros de transicao (W/A) e poucas poses
corretas; `--augment-l` gira/escala as amostras de L com a pose certa e
`--synthetic-l` acrescenta poses L sinteticas em varias orientacoes. Sem
isso o modelo aprende a chamar W/A de L e le um L de verdade como V.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libras.core.features import HandFeatures, HandHistory, hand_features
from libras.core.hand_tracker import Hand
from libras.data.synthetic import make_pose
from libras.signs.classifier import fit
from libras.signs.dactylology import DYNAMIC_LETTERS

# Em Libras 6 letras sao dinamicas (tem movimento): H, J, K, X, Y, Z. O
# movimento nao aparece num quadro estatico, entao elas saem do modelo e
# seguem pelas regras com historico. As outras 20 sao estaticas.
DEFAULT_DROP = set(DYNAMIC_LETTERS)

# mesma janela do runtime: HandHistory guarda ate 30 quadros da mao
WINDOW_MAX = 30

# teto do L aumentado: com muitas amostras reais, 150 copias por amostra
# fariam o L dominar o treino e o modelo passaria a ler outras letras como L.
L_AUGMENT_MAX = 600


def is_clean_l(f: HandFeatures) -> bool:
    """L de Libras: indicador esticado e medio/anelar/mininho dobrados.

    O coletor grava a transicao entre letras; sem este filtro, quadros de W
    ou de A entram rotulados como L e o modelo aprende a chamar essas poses
    de L. O polegar fica de fora porque em L ele sai lateral, mas a forma
    exata varia de mao para mao.
    """
    c = f.curl
    return bool(c[1] < 0.35 and c[2] > 0.65 and c[3] > 0.65 and c[4] > 0.65)


def _augment_l(landmarks, presence, handedness, rng, copies: int, noise: float):
    """Copias de uma amostra de L com rotacao, escala, deslocamento e ruido.

    As duas poses boas que sobram no dataset sao da mesma sessao; girar e
    escalar cobre as orientacoes que o usuario faz ao vivo sem inventar uma
    geometria nova (a pose do indicador e dos outros dedos vem do dado real).
    """
    base = np.asarray(landmarks, np.float32).copy()
    center = base[:, :2].mean(axis=0)
    out = []
    for _ in range(max(0, copies)):
        a = base.copy()
        theta = float(rng.uniform(-np.pi, np.pi))
        rot = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], np.float32
        )
        a[:, :2] = (a[:, :2] - center) @ rot.T * float(rng.uniform(0.85, 1.15)) + center
        a[:, :2] += rng.normal(0.0, 0.01, 2).astype(np.float32)
        a[:, :2] += rng.normal(0.0, noise, a[:, :2].shape).astype(np.float32)
        hand = Hand(landmarks=a, presence=float(presence), handedness=float(handedness))
        v = hand_features(hand).vector()
        if np.any(v):
            out.append(v)
    return out


def _synthetic_l(rng, count: int, noise: float):
    """Poses L sinteticas em varias orientacoes e geometrias, para o modelo
    nao ler V/G quando o tracking erra o meio/anular/mininho.
    """
    out = []
    for _ in range(max(0, count)):
        index_curl = float(rng.uniform(0.0, 0.25))
        # medio/anelar/mininho geralmente dobrados em L, mas o tracker pode
        # ler um pouco de extensao (entao o modelo tem que aprender a tolerar)
        mid_curl = float(rng.uniform(0.85, 1.0))
        ring_curl = float(rng.uniform(0.85, 1.0))
        pinky_curl = float(rng.uniform(0.80, 1.0))
        thumb_curl = float(rng.uniform(0.0, 0.2))
        hand = make_pose(
            curl=(thumb_curl, index_curl, mid_curl, ring_curl, pinky_curl),
            thumb_spread=float(rng.uniform(0.0, 50.0)),
            rotation=float(rng.uniform(-180.0, 180.0)),
            scale=float(rng.uniform(0.14, 0.22)),
        )
        a = hand.landmarks.copy()
        a[:, :2] += rng.normal(0.0, noise, a[:, :2].shape).astype(np.float32)
        v = hand_features(
            Hand(landmarks=a, presence=hand.presence, handedness=hand.handedness)
        ).vector()
        if np.any(v):
            out.append(v)
    return out


def load_features(
    path: Path,
    drop=DEFAULT_DROP,
    augment: int = 0,
    augment_noise: float = 0.006,
    seed: int = 0,
    clean_l: bool = True,
    augment_l: int = 0,
    synthetic_l: int = 0,
):
    """Le o .npz e devolve (X, y, groups), descartando features degeneradas.

    `groups` vem do dataset quando existe; dataset antigo (so quadros soltos)
    recebe um grupo por amostra, o que mantem a divisao treino/teste possivel
    -- so nao ha como agrupar rajadas que o arquivo nao registrou.

    `augment` copias com ruido gaussiano nos landmarks (x, y) por amostra,
    simulando o jitter do tracker ao vivo. As copias herdam o grupo da
    amostra original, entao a divisao por rajada nunca separa original e
    copia entre treino e teste.

    `clean_l` mantem so as amostras de L com a pose correta (indicador
    esticado, resto dobrado). `augment_l` gera copias giradas/escaladas de
    cada L limpo, com o total limitado a `L_AUGMENT_MAX` para o L nao
    dominar o treino quando houver muitas amostras reais; `synthetic_l`
    acrescenta poses L sinteticas em varias orientacoes. As copias herdam o
    grupo do L original, entao a divisao por rajada continua valendo.
    """
    d = np.load(path, allow_pickle=False)
    lm, labels = d["landmarks"], [str(x) for x in d["labels"]]
    presence, handedness = d["presence"], d["handedness"]
    groups = (
        d["groups"].astype(np.int64) if "groups" in d else np.arange(len(labels), dtype=np.int64)
    )
    rng = np.random.default_rng(seed)

    X, y, g = [], [], []
    l_rows = []  # (landmarks, presence, handedness, grupo) das amostras L limpas
    skipped_l = 0
    for i in range(len(labels)):
        if labels[i] in drop:
            continue
        hand = Hand(landmarks=lm[i], presence=float(presence[i]), handedness=float(handedness[i]))
        f = hand_features(hand)
        v = f.vector()
        if not np.any(v):  # features neutras: mao invalida
            continue
        if labels[i] == "L" and clean_l and not is_clean_l(f):
            skipped_l += 1
            continue
        X.append(v)
        y.append(labels[i])
        g.append(int(groups[i]))
        if labels[i] == "L":
            l_rows.append((lm[i], presence[i], handedness[i], int(groups[i])))
        for _ in range(max(0, augment)):
            noisy = lm[i].copy()
            noisy[:, :2] += rng.normal(0.0, augment_noise, noisy[:, :2].shape).astype(np.float32)
            hand = Hand(
                landmarks=noisy, presence=float(presence[i]), handedness=float(handedness[i])
            )
            X.append(hand_features(hand).vector())
            y.append(labels[i])
            g.append(int(groups[i]))

    if skipped_l:
        print(
            f"L: {skipped_l} amostras fora da pose correta (indicador esticado) ignoradas",
            file=sys.stderr,
        )

    copies_l = 0
    if l_rows and augment_l > 0:
        copies_l = max(1, min(augment_l, L_AUGMENT_MAX // len(l_rows)))
    for landmarks, p, h, group in l_rows:
        for v in _augment_l(landmarks, p, h, rng, copies_l, augment_noise):
            X.append(v)
            y.append("L")
            g.append(group)

    if l_rows:
        l_groups = [group for _, _, _, group in l_rows]
        for j, v in enumerate(_synthetic_l(rng, synthetic_l, augment_noise)):
            X.append(v)
            y.append("L")
            g.append(l_groups[j % len(l_groups)])

    return np.array(X, np.float32), y, g


def report(model, X, y, classes, titulo="teste") -> float:
    pred = model.predict_proba(X).argmax(axis=1)
    idx = {c: i for i, c in enumerate(classes)}
    true = np.array([idx[c] for c in y])
    acc = float((pred == true).mean())

    print(f"acuracia de {titulo}: {acc:.3f}  ({len(y)} amostras, {len(classes)} letras)")
    # confusoes: onde o modelo erra, com que frequencia
    conf: dict = {}
    for t, p in zip(true, pred, strict=False):
        if t != p:
            key = (classes[t], classes[p])
            conf[key] = conf.get(key, 0) + 1
    if conf:
        piores = sorted(conf.items(), key=lambda kv: -kv[1])[:10]
        print("confusoes mais comuns (verdade -> previsto):")
        for (a, b), n in piores:
            print(f"  {a} -> {b}: {n}")
    return acc


def split_bursts(X, y, bursts, frac=0.2, seed=0):
    """Segura `frac` dos GRUPOS (rajadas) de cada letra para teste.

    A divisao por amostra vazaria: quadros consecutivos da mesma rajada sao
    quase duplicatas (no modelo estatico) e janelas da mesma rajada
    compartilham a mesma trajetoria (no temporal), entao treino e teste
    teriam duplicatas. O grupo inteiro de uma letra fica de um lado so.

    Devolve (treino, teste, indices) em que `indices` e o par de listas de
    posicoes usadas em cada lado -- quem testa a funcao precisa poder
    verificar o vazamento por rajada, nao so por amostra.
    """
    rng = np.random.default_rng(seed)
    letra = np.array(y)
    grupo = np.array(bursts)
    tr, te = [], []
    for c in sorted(set(y)):
        ids = np.flatnonzero(letra == c)
        rajadas = np.unique(grupo[ids])
        rng.shuffle(rajadas)
        n = max(1, int(round(len(rajadas) * frac))) if len(rajadas) > 2 else 0
        te_rajadas = set(rajadas[:n].tolist())
        for i in ids:
            (te if int(grupo[i]) in te_rajadas else tr).append(int(i))
    return (X[tr], [y[i] for i in tr]), (X[te], [y[i] for i in te]), (tr, te)


def _history(frames):
    """HandHistory de uma lista (Hand, t), com motion() a cada push.

    No app, `recognise` chama `history.vector()` a todo quadro e a
    aceleracao usa a velocidade do quadro anterior (`_last_vel`). Aqui cada
    push roda `motion()` tambem, para a janela ter o mesmo encadeamento.
    """
    hist = HandHistory()
    for hand, t in frames:
        hist.push(hand, t)
        hist.motion()
    return hist


def burst_windows(frames, label, min_len: int = 4, max_len: int = WINDOW_MAX):
    """Janelas suficientes de uma rajada: os ultimos `min_len`..`max_len` quadros.

    Imita como o modelo temporal ve a mao no app: sempre a parte mais
    recente da track (ate 30 quadros), mid-gesto ou fim-de-gesto. A rajada
    inteira rende `min(len, max_len) - min_len + 1` janelas.
    """
    n = min(len(frames), max_len)
    return [
        (_history(frames[-k:]), label) for k in range(min_len, n + 1)
    ]


def load_windows(path: Path, min_len: int = 4):
    """(janela, letra, id_da_rajada) por janela temporal; None sem grupos.

    Dataset antigo nao tem `groups`/`times` (so quadros soltos); sem
    sequencia nao ha movimento para aprender, e o treino temporal sai de
    cena com um aviso -- o modelo estatico continua valendo.
    """
    d = np.load(path, allow_pickle=False)
    if "groups" not in d or "times" not in d:
        return None
    lm = d["landmarks"]
    labels = [str(x) for x in d["labels"]]
    presence = d["presence"]
    handedness = d["handedness"]
    groups = d["groups"].astype(np.int64)
    times = d["times"].astype(np.float64)

    janelas: list = []
    ids_rajada: list = []
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        if len(ids) < min_len:
            continue
        frames = []
        for i in ids:
            hand = Hand(
                landmarks=lm[i], presence=float(presence[i]), handedness=float(handedness[i])
            )
            mao = hand_features(hand)
            if float(presence[i]) < 0.5 or not np.any(mao.tips):
                # mao ausente ou degenerada no meio da rajada (o vetor cheio
                # nunca e zero por causa dos cos de orientacao; o `tips` e)
                continue
            frames.append((hand, float(times[i])))
        let = labels[ids[0]]
        for janela in burst_windows(frames, let, min_len):
            janelas.append(janela)
            ids_rajada.append(int(g))
    return janelas, ids_rajada


def train_motion(src: Path, out: Path, iters: int, lr: float, min_len: int = 4) -> int:
    """Modelo temporal: HandHistory.vector() (pose + movimento + trajetoria).

    Cobre as 6 letras dinamicas (H, J, K, X, Y, Z), que o modelo estatico nao
    representa. Cada rajada do dataset rende varias janelas suficientes (ver
    `burst_windows`), e a divisao treino/teste e por RAJADA (`split_bursts`).
    """
    carregado = load_windows(src, min_len)
    if not carregado:
        print(
            "sem sequencias no dataset: regrave com tools/collect_samples.py "
            "(cada rajada de uma letra forma um grupo)",
            file=sys.stderr,
        )
        return 1
    janelas, ids_rajada = carregado

    X = np.array([h.vector() for h, _ in janelas], np.float32)
    y = [letra for _, letra in janelas]
    n_rajadas = len(set(ids_rajada))
    print(f"{len(y)} janelas de {n_rajadas} rajadas, {len(set(y))} letras")
    cont = {}
    for let, bid in zip(y, ids_rajada, strict=True):
        cont.setdefault(let, set()).add(bid)
    print("rajadas por letra:", " ".join(f"{c}:{len(v)}" for c, v in sorted(cont.items())))

    (Xtr, ytr), (Xte, yte), _ = split_bursts(X, y, ids_rajada)
    classes = sorted(set(y))
    model = fit(Xtr, ytr, classes=classes, iters=iters, lr=lr)
    print("--- treino ---")
    report(model, Xtr, ytr, classes, "treino")
    if yte:
        print("--- teste ---")
        report(model, Xte, yte, classes, "teste")
    full = fit(X, y, classes=classes, iters=iters, lr=lr)
    full.save(out)
    print(f"modelo temporal salvo em {out} ({len(classes)} classes)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", default="data/samples.npz")
    ap.add_argument("--out", default="models/dactylology_clf.npz")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=0.5)
    ap.add_argument(
        "--keep-motion",
        action="store_true",
        help="inclui as 6 dinamicas (H,J,K,X,Y,Z) no modelo estatico",
    )
    ap.add_argument(
        "--augment",
        type=int,
        default=0,
        help="copias com ruido por amostra (simula o jitter do tracker)",
    )
    ap.add_argument(
        "--augment-l",
        type=int,
        default=150,
        help="copias giradas/escaladas por amostra de L com a pose correta "
        "(total limitado a ~600)",
    )
    ap.add_argument(
        "--synthetic-l",
        type=int,
        default=150,
        help="poses L sinteticas em varias orientacoes (so com L real no dataset)",
    )
    ap.add_argument(
        "--motion",
        action="store_true",
        help="treina o modelo TEMPORAL (HandHistory.vector()) em vez "
        "do estatico: cobre H, J, K, X, Y, Z; salva em "
        "models/dactylology_motion_clf.npz",
    )
    ap.add_argument(
        "--min-janela",
        type=int,
        default=4,
        help="quadros minimos por janela temporal (a menor rajada do dataset "
        "tem de ter esse tamanho ou mais)",
    )
    args = ap.parse_args(argv)

    src = Path(args.samples)
    if not src.exists():
        print(f"dataset nao encontrado: {src}. Rode tools/collect_samples.py", file=sys.stderr)
        return 1

    if args.motion:
        out = (
            Path(args.out)
            if args.out != "models/dactylology_clf.npz"
            else Path("models/dactylology_motion_clf.npz")
        )
        return train_motion(src, out, args.iters, args.lr, args.min_janela)

    drop = set() if args.keep_motion else DEFAULT_DROP
    X, y, groups = load_features(
        src,
        drop,
        augment=args.augment,
        augment_l=args.augment_l,
        synthetic_l=args.synthetic_l,
    )
    if len(y) == 0:
        print("dataset vazio depois dos filtros", file=sys.stderr)
        return 1

    print(f"{len(y)} amostras, {len(set(y))} letras")
    cont = {c: y.count(c) for c in sorted(set(y))}
    print("por letra:", " ".join(f"{c}:{cont[c]}" for c in cont))

    (Xtr, ytr), (Xte, yte), _ = split_bursts(X, y, groups)
    classes = sorted(set(y))
    model = fit(Xtr, ytr, classes=classes, iters=args.iters, lr=args.lr)

    print("--- treino ---")
    report(model, Xtr, ytr, classes, "treino")
    if yte:
        print("--- teste ---")
        report(model, Xte, yte, classes, "teste")

    # modelo final treinado com TODAS as amostras
    full = fit(X, y, classes=classes, iters=args.iters, lr=args.lr)
    full.save(args.out)
    print(f"modelo salvo em {args.out} ({len(classes)} classes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
