"""Grava amostras rotuladas de datilologia para treinar um classificador.

Uso:
    python tools/collect_samples.py                     # webcam 0
    python tools/collect_samples.py --camera 1
    python tools/collect_samples.py --out data/samples.npz
    python tools/collect_samples.py --replace LC        # regrava L e C do zero

Modo guiado, para as letras dinamicas (cada rajada tem tamanho fixo):
    python tools/collect_samples.py --letras HJKXYZ --burst 36

Controles (janela):
    A..Z     escolhe a letra e comeca a gravar essa letra
    ESPACO   pausa / continua a gravacao (modo livre)
    ENTER    dispara uma rajada guiada (contagem + --burst quadros; modo --letras)
    0        reinicia as amostras DESTA sessao (nao mexe nas ja salvas)
    ESC      salva e sai

O que e salvo sao os 21 landmarks (x, y, z normalizados) de cada quadro
gravado, nao as features prontas: assim o dataset sobrevive a mudancas no
extrator de features. O treino recompoe as features a partir dos landmarks.

No modo livre, cada rajada de gravacao de uma letra forma um GRUPO
(`groups`): os quadros consecutivos do mesmo grupo dao as features de
movimento no treino do classificador temporal (letras dinamicas H, J, K,
X, Y, Z). `times` guarda o timestamp de cada quadro para as velocidades
nao mentirem nos vao da gravacao.

No modo guiado (`--letras`), uma rajada comeca com contagem regressiva
(`--pre` s) e termina so depois de `--burst` quadros com a mao vista
(36 ~ 1.2 s a 30 fps) -- assim todas as rajadas das 6 dinamicas ficam do
mesmo tamanho e com movimento comparavel. Ao fim de cada rajada, o
deslocamento da mao e medido e rajadas quase paradas sao marcadas na
tela: letra dinamica sem movimento nao treina nada.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libras.core.features import HandHistory
from libras.core.hand_tracker import HandTracker
from libras.signs.dactylology import DYNAMIC_LETTERS, LETTERS

WINDOW = "Gravar amostras (A-Z)"
ALPHABET = [let.name for let in LETTERS]


def decode_letras(texto: str) -> list:
    """'hjkxyz' | 'H, J, K' -> ['H','J','K','X','Y','Z'] (sem repetir).

    Letras fora do alfabeto sao ignoradas, e a ordem de quem pediu e
    mantida -- a lista do modo guiado segue a ordem do usuario.
    """
    letras = []
    seen = set()
    for ch in texto.upper():
        if ch.isalpha() and ch in ALPHABET and ch not in seen:
            letras.append(ch)
            seen.add(ch)
    return letras


def load_dataset(path: Path):
    """Le um .npz anterior, se existir; senao devolve arrays vazios.

    `groups` e `times` sao opcionais: datasets antigos nao os tem, e o treino
    temporal simplesmente nao roda sobre eles. Para nao vazaram treino, um
    dataset sem grupos recebe UM GRUPO POR QUADRO: quadros soltos nunca
    formam janela temporal (grupo menor que `min_len`) e nao colidem com os
    grupos das rajadas novas.
    """
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if "groups" in d:
            groups = d["groups"].astype(np.int32)
        else:
            groups = np.arange(len(d["labels"]), dtype=np.int32)
        times = (
            d["times"].astype(np.float64)
            if "times" in d
            else np.zeros(len(d["labels"]), np.float64)
        )
        return (
            d["landmarks"],
            d["labels"],
            d["presence"],
            d["handedness"],
            groups,
            times,
        )
    return (
        np.zeros((0, 21, 3), np.float32),
        np.zeros(0, "U1"),
        np.zeros(0, np.float32),
        np.zeros(0, np.float32),
        np.zeros(0, np.int32),
        np.zeros(0, np.float64),
    )


def save_dataset(path: Path, lm, labels, presence, handedness, groups, times) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        landmarks=lm.astype(np.float32),
        labels=labels.astype("U1"),
        presence=presence.astype(np.float32),
        handedness=handedness.astype(np.float32),
        groups=groups.astype(np.int32),
        times=times.astype(np.float64),
    )


def draw(frame, label, recording, counts, session, total, fps, guia=None):
    out = frame.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 84), (18, 18, 18), -1)
    letra = label or "-"
    cor = (0, 220, 0) if recording else (140, 140, 140)
    estado = "GRAVANDO" if recording else ("pausado" if label else "escolha uma letra")
    cv2.putText(out, f"{letra}   {estado}", (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.2, cor, 3)
    sessao_txt = f"desta sessao: {session}   total: {total}   {fps:.0f} fps"
    cv2.putText(out, sessao_txt, (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    # contagem por letra ja gravada
    parts = [f"{k}:{v}" for k, v in sorted(counts.items())]
    linha = "  ".join(parts)
    cv2.putText(out, linha[-90:], (16, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
    cv2.putText(
        out,
        "[A-Z] letra  [espaco] pausa  [ENTER] rajada  [0] limpar  [ESC] sair",
        (16, h - 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (120, 120, 120),
        1,
    )
    if guia:
        # contagem regressiva: um digito grande no meio, para se preparar
        if guia.get("contagem") is not None:
            cv2.putText(
                out,
                str(max(1, int(round(guia["contagem"])))),
                (w // 2 - 30, h // 2 + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                3.0,
                (90, 220, 255),
                8,
            )
            aviso = "PREPARE O MOVIMENTO"
            if label in DYNAMIC_LETTERS:
                aviso = f"PREPARE O MOVIMENTO DA {label}"
            cv2.putText(
                out,
                aviso,
                (w // 2 - 260, h // 2 + 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (90, 220, 255),
                2,
            )
        if guia.get("resto") is not None:
            feito = guia["burst"] - guia["resto"]
            cv2.putText(
                out,
                f"rajada {feito}/{guia['burst']}  [{letra}]",
                (w // 2 - 120, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (80, 255, 80),
                2,
            )
        if guia.get("msg"):
            cv2.putText(
                out,
                guia["msg"],
                (16, h - 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (150, 200, 255),
                2,
            )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/samples.npz")
    ap.add_argument("--models", default="models")
    ap.add_argument(
        "--stride",
        type=int,
        default=2,
        help="grava um quadro a cada N (evita amostras quase iguais)",
    )
    ap.add_argument("--min-presence", type=float, default=0.6)
    ap.add_argument(
        "--replace",
        default="",
        help="letras a descartar do dataset antes de gravar (ex.: 'LC' regrava L e C do zero)",
    )
    ap.add_argument(
        "--letras",
        default="",
        help="modo guiado para as letras listadas (ex.: 'HJKXYZ', aceita virgulas): "
        "ENTER dispara contagem + rajada de tamanho fixo que termina sozinha",
    )
    ap.add_argument(
        "--burst",
        type=int,
        default=36,
        help="quadros por rajada guiada (36 ~ 1.2 s a 30 fps)",
    )
    ap.add_argument(
        "--pre",
        type=float,
        default=1.0,
        help="segundos de contagem regressiva antes de cada rajada guiada",
    )
    args = ap.parse_args(argv)

    guiado = decode_letras(args.letras)
    if args.letras.strip() and not guiado:
        print(f"--letras sem letra valida: {args.letras!r}", file=sys.stderr)
        return 1
    burst_total = max(4, int(args.burst))

    out_path = Path(args.out)
    lm, labels, presence, handedness, groups, times = load_dataset(out_path)
    next_group = int(groups.max()) + 1 if len(groups) else 0

    # Regravar uma letra so faz sentido se as amostras velhas dela sairem:
    # senao o modelo continua aprendendo com o rotulo ruidoso que motivou a
    # regravacao. `--replace LC` tira L e C do dataset antes de comecar.
    drop = {c.upper() for c in args.replace if c.strip()}
    if drop:
        keep = np.array([str(v) not in drop for v in labels])
        removidas = len(labels) - int(keep.sum())
        lm, labels = lm[keep], labels[keep]
        presence, handedness = presence[keep], handedness[keep]
        groups, times = groups[keep], times[keep]
        next_group = int(groups.max()) + 1 if len(groups) else 0
        print(f"--replace: removidas {removidas} amostras de {sorted(drop)}")

    n_base = len(labels)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"nao consegui abrir a camera {args.camera}", file=sys.stderr)
        return 1
    tracker = HandTracker(args.models, max_hands=1)

    label = None
    recording = False
    session = 0
    frame_i = 0
    prev = time.time()
    fps = 0.0

    # estado do modo guiado: contagem em curso, quadros restantes da rajada
    # e a mao ja vista nela (para o diagnostico de movimento no fim)
    conta_ate = None
    resto = 0
    rajada_hands: list = []
    rajada_times: list = []
    msg_guia = ""
    if guiado:
        label = guiado[0]

    def iniciar_rajada():
        """Contagem e depois rajada de tamanho fixo (modo guiado).

        Com rajada em contagem ou em gravacao, Enter/espaco sao ignorados.
        """
        nonlocal conta_ate, msg_guia
        if conta_ate is not None or resto > 0:
            return
        conta_ate = time.time() + args.pre
        msg_guia = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        frame_i += 1

        hands = tracker.process(frame)
        hand = hands[0] if hands else None
        gravou = False

        # contagem acabou: comeca a rajada guiada (grupo novo)
        if conta_ate is not None and now >= conta_ate:
            conta_ate = None
            resto = burst_total
            recording = True
            rajada_hands = []
            rajada_times = []
            next_group += 1  # nova rajada: novo grupo temporal

        if (
            hand is not None
            and recording
            and label is not None
            and hand.presence >= args.min_presence
            and (guiado or frame_i % max(args.stride, 1) == 0)
        ):
            lm = np.concatenate([lm, hand.landmarks[None, :, :3].astype(np.float32)])
            labels = np.concatenate([labels, np.array([label], "U1")])
            presence = np.append(presence, hand.presence).astype(np.float32)
            handedness = np.append(handedness, hand.handedness).astype(np.float32)
            # mesmo grupo ate trocar de letra: os quadros consecutivos da
            # rajada sao a sequencia que treina o modelo temporal
            groups = np.append(groups, next_group).astype(np.int32)
            times = np.append(times, now).astype(np.float64)
            session += 1
            gravou = True
            rajada_hands.append(hand)
            rajada_times.append(now)
            if guiado and resto > 0:
                resto -= 1
                if resto == 0:  # rajada guiada completa
                    recording = False
                    hist = HandHistory()
                    for h, t in zip(rajada_hands, rajada_times, strict=False):
                        hist.push(h, t)
                    disp = hist.displacement()
                    if label in DYNAMIC_LETTERS and disp < 0.15:
                        msg_guia = (
                            f"{label}: rajada quase parada "
                            f"(deslocamento {disp:.2f}) -- repita com mais movimento"
                        )
                    else:
                        msg_guia = f"{label}: rajada gravada (deslocamento {disp:.2f})"
                    rajada_hands, rajada_times = [], []

        if hand is not None:
            px = hand.landmarks[:, :2] * np.array([frame.shape[1], frame.shape[0]])
            for x, y in px.astype(int):
                cv2.circle(frame, (x, y), 3, (0, 180, 255), -1)

        counts = {L: int(np.sum(labels[n_base:] == L)) for L in ALPHABET}
        counts = {k: v for k, v in counts.items() if v}
        if gravou:
            cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
        guia = None
        if guiado:
            guia = {
                "contagem": None if conta_ate is None else conta_ate - now,
                "resto": None if resto <= 0 else resto,
                "burst": burst_total,
                "msg": msg_guia,
            }
        cv2.imshow(
            WINDOW, draw(frame, label, recording, counts, session, len(labels), fps, guia)
        )
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC: sai (Q e uma letra!)
            break
        elif key in (ord(" "), 13):  # espaco: pausa livre / Enter: rajada guiada
            if guiado:
                iniciar_rajada()
            else:
                recording = not recording
        elif key == ord("0"):
            lm, labels, presence, handedness = (
                lm[:n_base],
                labels[:n_base],
                presence[:n_base],
                handedness[:n_base],
            )
            groups, times = groups[:n_base], times[:n_base]
            next_group = int(groups.max()) + 1 if len(groups) else 0
            session = 0
        elif 97 <= key <= 122:  # a..z
            letra = chr(key).upper()
            if letra in ALPHABET:
                label = letra
                recording = not guiado  # guiado grava so por contagem
                if not guiado:
                    next_group += 1  # nova rajada: novo grupo temporal

    cap.release()
    cv2.destroyAllWindows()
    save_dataset(out_path, lm, labels, presence, handedness, groups, times)
    n_grupos = len(np.unique(groups[n_base:])) if len(groups[n_base:]) else 0
    print(
        f"salvo {len(labels)} amostras em {out_path} "
        f"(+{len(labels) - n_base} nesta sessao, {n_grupos} grupos)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
