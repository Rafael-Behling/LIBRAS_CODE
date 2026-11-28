"""Aplicacao webcam: reconhece Libras e mostra a frase em portugues.

Uso:
    python app.py                # webcam 0
    python app.py --camera 1
    python app.py --source video.mp4
    libras                       # comando instalado com o pacote

O loop principal de video e teclado fica em `main`; as pecas de apoio:

    `Tuning`       ajustes persistidos das teclas + / - / [ / ],
                   recuperados a cada execucao de models/tuning.json
    `MissLogger`   grava os quadros das leituras que o usuario rejeitou com
                   B (tecla), para rotular depois com tools/relabel_misses.py
    `Speaker`      sintese de voz opcional (espeak-ng/espeak) para o lado
                   ouvinte: a frase pode ser falada com S ou ao ser salva

Controles (Janela de video):
    ESPACO  confirma a letra em leitura (forca a entrada na frase)
    B       apaga o ultimo caractere
    C       limpa a frase
    ENTER   salva a frase no historico (e fala, com --tts)
    S       fala a frase atual (se houver espeak-ng no sistema)
    + / -   sobe / desce o piso de confianca (min_score)
    [ / ]   encolhe / amplia a margem de votos (vote_margin)
    H       abre o historico
    T       alterna o tema claro/escuro
    ?       abre a lista de atalhos
    Q/ESC   sai

Com --log-misses, apagar (B) uma letra que acabou de entrar grava os landmarks
dela no arquivo: depois `tools/relabel_misses.py --as <letra certa>` rotula e
anexa ao dataset de treino.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .core.features import HandHistory
from .core.hand_tracker import TRACK_MATCH_DIST, Hand, HandTracker
from .core.phrase import PhraseBuilder
from .signs.classifier import LetterClassifier
from .signs.dactylology import LetterGuess, recognise
from .ui import Hud, HudState, get_theme

WINDOW = "Libras -> Português"

_SCREEN_CACHE: tuple[tuple[int, int] | None, bool] = (None, False)


def _screen_size() -> tuple[int, int] | None:
    """Resolucao do monitor, se o ambiente grafico deixar perguntar."""
    global _SCREEN_CACHE
    value, done = _SCREEN_CACHE
    if done:
        return value
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        value = (int(root.winfo_screenwidth()), int(root.winfo_screenheight()))
        root.destroy()
    except Exception:
        value = None
    _SCREEN_CACHE = (value, True)
    return value


def _fit_window(w: int, h: int) -> tuple[int, int]:
    """Clampa o tamanho da janela para caber no monitor."""
    screen = _screen_size()
    if screen is None:
        return w, h
    max_w = int(screen[0] * 0.9)
    max_h = int(screen[1] * 0.9)
    if w <= max_w and h <= max_h:
        return w, h
    f = min(max_w / w, max_h / h)
    return int(w * f), int(h * f)

MIN_SCORE_RANGE = (0.2, 0.9)
VOTE_MARGIN_RANGE = (0.3, 0.95)
MISS_FRAMES = 30  # quadros de contexto guardados por leitura errada

# teclas + / - / [ / ] -> (atributo, passo, faixa, rotulo): em cima do mesmo
# _clamp/atribuicao/salvar/notificar para valores iguais de passo no tuning
_TUNING_KEYS: dict[int, tuple[str, float, tuple[float, float], str]] = {
    ord("+"): ("min_score", +0.05, MIN_SCORE_RANGE, "piso de confianca"),
    ord("="): ("min_score", +0.05, MIN_SCORE_RANGE, "piso de confianca"),
    ord("-"): ("min_score", -0.05, MIN_SCORE_RANGE, "piso de confianca"),
    ord("_"): ("min_score", -0.05, MIN_SCORE_RANGE, "piso de confianca"),
    ord("["): ("vote_margin", -0.05, VOTE_MARGIN_RANGE, "margem de votos"),
    ord("{"): ("vote_margin", -0.05, VOTE_MARGIN_RANGE, "margem de votos"),
    ord("]"): ("vote_margin", +0.05, VOTE_MARGIN_RANGE, "margem de votos"),
    ord("}"): ("vote_margin", +0.05, VOTE_MARGIN_RANGE, "margem de votos"),
}

TUNING_PATH = Path("models/tuning.json")

# sintetizadores de voz aceitos, na ordem de preferencia
SPEAK_BINS = ("espeak-ng", "espeak")


def _clamp(value: float, limits: tuple) -> float:
    lo, hi = limits
    return float(min(hi, max(lo, value)))


def _apply_tuning_key(key: int, tuning: Tuning, builder: PhraseBuilder, hud: Hud) -> None:
    """Aplica uma tecla de tuning (+ / - / [ / ]): passo, clamp e persistencia.

    Sincroniza o `PhraseBuilder` com o valor novo, grava em models/tuning.json
    e avisa na interface. A tabela de passos fica em `_TUNING_KEYS`, e o
    helper e testavel sem GUI.
    """
    attr, delta, limits, label = _TUNING_KEYS[key]
    value = _clamp(getattr(tuning, attr) + delta, limits)
    # passo de 0.05: arredonda em 3 casas para o tuning.json nao acumular
    # ruido binario (0.6 - 0.05 == 0.54999... em ponto flutuante)
    value = round(value, 3)
    setattr(tuning, attr, value)
    setattr(builder, attr, value)
    tuning.save()
    hud.notify(f"{label}: {value:.2f}")


@dataclass
class Tuning:
    """Ajustes persistidos das teclas + / - / [ / ].

    Ficam em models/tuning.json e valem nas proximas execucoes. Valores fora
    da faixa util sao recortados ao carregar, nunca ao mostrar.
    """

    min_score: float = 0.5
    vote_margin: float = 0.6

    @classmethod
    def load(cls, path: Path = TUNING_PATH) -> Tuning:
        """Le o tuning salvo; qualquer arquivo invalido cai no padrao.

        O JSON e editavel a mao, entao o conteudo pode ser qualquer coisa:
        `null`, lista, valor nao numerico ou NaN. Cada campo invalido e
        ignorado isoladamente -- um `min_score` ruim nao descarta a
        `vote_margin` que estava certa.
        """
        try:
            d = json.loads(path.read_text())
        except (OSError, ValueError):
            return cls()
        if not isinstance(d, dict):
            return cls()
        tuning = cls()
        for attr, limits in (("min_score", MIN_SCORE_RANGE), ("vote_margin", VOTE_MARGIN_RANGE)):
            try:
                value = float(d[attr])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(value):
                setattr(tuning, attr, _clamp(value, limits))
        return tuning

    def save(self, path: Path = TUNING_PATH) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"min_score": self.min_score, "vote_margin": self.vote_margin}, indent=2)
            )
        except OSError:
            pass


def append_misses(
    path: Path, frames: list, letter: str, times: list, group: int
) -> None:
    """Anexa os quadros de uma leitura rejeitada ao arquivo de misses."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lm_novos = np.stack([f.landmarks[:, :3] for f in frames]).astype(np.float32)
    pr_novos = np.array([f.presence for f in frames], np.float32)
    hd_novos = np.array([f.handedness for f in frames], np.float32)
    ts_novos = np.array(times[: len(frames)], np.float64)
    lt_novos = np.array([letter] * len(frames), "U1")
    gi_novos = np.array([group] * len(frames), np.int32)
    if path.exists():
        d = np.load(path, allow_pickle=False)
        np.savez_compressed(
            path,
            landmarks=np.concatenate([d["landmarks"], lm_novos]),
            presence=np.concatenate([d["presence"], pr_novos]),
            handedness=np.concatenate([d["handedness"], hd_novos]),
            times=np.concatenate([d["times"], ts_novos]),
            letters=np.concatenate([d["letters"], lt_novos]),
            groups=np.concatenate([d["groups"], gi_novos]),
        )
    else:
        np.savez_compressed(
            path,
            landmarks=lm_novos,
            presence=pr_novos,
            handedness=hd_novos,
            times=ts_novos,
            letters=lt_novos,
            groups=gi_novos,
        )


class MissLogger:
    """Contexto de quadros para as leituras que o usuario apagar.

    Durante a leitura, guarda os landmarks dos ultimos quadros com leitura;
    quando uma letra entra na frase, esses quadros ficam pendentes; se o
    usuario apagar (B) logo depois, sao eles que vao para o arquivo de
    misses (o rotulo gravado e a letra ERRADA -- a rejeitada).

    Cada leitura rejeitada forma um GRUPO, o mesmo esquema temporal das
    rajadas do `tools/collect_samples.py`, entao letras dinamicas gravadas
    por aqui tambem treinam o modelo de movimento.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._buf: deque = deque(maxlen=MISS_FRAMES)
        self._times: deque = deque(maxlen=MISS_FRAMES)
        self._grupo = -1
        self._letra = ""
        self._pendentes: list = []
        self._tempos: list = []

    def frame(self, guess: LetterGuess | None, hand: Hand | None, now: float) -> None:
        if guess is not None and hand is not None:
            self._buf.append(hand)
            self._times.append(now)
        elif self._buf:
            self._buf.clear()  # mao sumiu no meio: contexto virou ruido
            self._times.clear()

    def aceitou(self, letra: str) -> bool:
        """A letra `letra` acabou de entrar na frase: guarda o contexto."""
        if not self._buf:
            return False
        self._letra = letra
        self._grupo += 1
        self._pendentes = list(self._buf)
        self._tempos = list(self._times)
        return True

    def rejeitou(self, texto: str) -> str | None:
        """B apertou: grava no arquivo se a letra pendente ainda e a ultima.

        Devolve a letra gravada (o rotulo ERRADO) ou None quando nao ha
        gravacao -- o usuario apagou algo mais antigo, ou nao ha contexto.
        """
        if self._letra and self._pendentes and texto.endswith(self._letra):
            letra = self._letra
            append_misses(self.path, self._pendentes, letra, self._tempos, self._grupo)
            self._letra = ""
            self._pendentes = []
            self._tempos = []
            return letra
        self._letra = ""
        self._pendentes = []
        self._tempos = []
        return None


class Speaker:
    """Sintese de voz opcional, para o lado ouvinte.

    A direcao e Libras -> texto, e o texto serve a quem le no mundo ouvinte;
    um TTS deixa a conversa ser acompanhada sem olhar a tela. Usa o espeak
    de funcoes de sistema (binarios `espeak-ng` ou `espeak`): sem nuvem e
    sem configuracao, e cada frase parte de um thread daemon curto -- um
    por vez, para frases nao se sobrepor.

    Sem espeak no sistema, `available` fica falso e `say` devolve False: a
    interface avisa, e o loop de video nao quebra por causa disso.
    """

    def __init__(self, bin_name: str | None = None):
        bin_name = bin_name or next((b for b in SPEAK_BINS if shutil.which(b)), None)
        self._bin = bin_name
        self.voice = "pt-br"
        self._thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return self._bin is not None

    def say(self, text: str) -> bool:
        """Fala `texto`; True quando falou (ou ja esta falando)."""
        text = (text or "").strip()
        if not text or not self.available:
            return False
        if self._thread is not None and self._thread.is_alive():
            return True  # ja falando: frases nao se empilham
        bin_name, voice, frase = self._bin, self.voice, text

        def fala() -> None:
            with contextlib.suppress(OSError):
                # argv fixo: binario achado no sistema (+ "-v", voz, frase)
                subprocess.Popen(  # noqa: S603
                    [bin_name, "-v", voice, frase],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ).wait()

        self._thread = threading.Thread(target=fala, daemon=True)
        self._thread.start()
        return True


def _match_history(histories: list, center: np.ndarray) -> HandHistory:
    """Casa a mao com o historico anterior pela distancia do centro.

    Uma chave pela posicao (round(x*1000)) picaria a track a cada quadro --
    o centro anda ~0.001/frame e nasceria um historico novo por quadro,
    matando as features de movimento (J/Z).
    """
    best, best_d = None, TRACK_MATCH_DIST
    for h in histories:
        if h.centers:
            d = float(np.linalg.norm(h.centers[-1] - center))
            if d < best_d:
                best, best_d = h, d
    return best if best is not None else HandHistory()


def _open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture | None, str]:
    src = args.source if args.source is not None else args.camera
    cap = cv2.VideoCapture(src)
    if cap.isOpened():
        return cap, ""
    return None, f"nao consegui abrir {'o video ' + str(src) if args.source else f'a camera {src}'}"


def _init_window(args: argparse.Namespace, display: np.ndarray) -> None:
    """Cria a janela de video uma vez, ja no tamanho da primeira exibicao.

    Redimensionar a cada quadro brigava com o usuario (o resize manual era
    desfeito no quadro seguinte) e custava uma chamada de janela por frame.
    O tamanho nao muda com o video, entao o setup fica fora do loop.
    """
    if args.fullscreen:
        cv2.namedWindow(WINDOW, cv2.WINDOW_FULLSCREEN)
        return
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if args.width and args.height:
        w, h = _fit_window(args.width, args.height)
    else:
        h, w = display.shape[:2]
        w, h = _fit_window(int(w * 1.3), int(h * 1.3))
    cv2.resizeWindow(WINDOW, w, h)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", help="arquivo de video no lugar da webcam")
    ap.add_argument("--models", default="models")
    ap.add_argument("--hold", type=int, default=5, help="quadros que a letra precisa se sustentar")
    ap.add_argument("--max-hands", type=int, default=2)
    ap.add_argument(
        "--palm-every",
        type=int,
        default=2,
        help="detector de palma a cada N quadros (1 = todo quadro); o landmarker roda sempre",
    )
    ap.add_argument("--width", type=int, default=None, help="largura da janela de exibicao")
    ap.add_argument("--height", type=int, default=None, help="altura da janela de exibicao")
    ap.add_argument("--fullscreen", action="store_true", help="abre em tela cheia")
    ap.add_argument(
        "--no-gui",
        action="store_true",
        help="nao abre janela: util para testar com --source em maquina sem display ou em servidor",
    )
    ap.add_argument(
        "--theme",
        choices=["dark", "light"],
        default="dark",
        help="tema da interface (T alterna em tempo de execucao)",
    )
    ap.add_argument(
        "--classifier",
        default=None,
        help="modelo treinado (padrao: models/dactylology_clf.npz se existir)",
    )
    ap.add_argument(
        "--motion-classifier",
        default=None,
        help="modelo temporal para as letras de movimento "
        "(padrao: models/dactylology_motion_clf.npz se existir)",
    )
    ap.add_argument(
        "--log-misses",
        metavar="ARQUIVO",
        help="grava os quadros das leituras que o usuario apagar "
        "(ex.: data/misses.npz); depois "
        "tools/relabel_misses.py --as <letra> anexa ao dataset",
    )
    ap.add_argument(
        "--tts",
        action="store_true",
        help="fala automaticamente cada frase salva (ENTER); exige "
        "espeak-ng ou espeak no sistema, e S fala a frase atual a qualquer momento",
    )
    return ap.parse_args(argv)


def _setup_models(
    args: argparse.Namespace,
) -> tuple[LetterClassifier | None, LetterClassifier | None]:
    clf_path = (
        Path(args.classifier) if args.classifier else Path(args.models) / "dactylology_clf.npz"
    )
    classifier = LetterClassifier.load(clf_path) if clf_path.exists() else None
    if classifier is not None:
        print(f"classificador: {clf_path} ({len(classifier.classes)} letras)")
    else:
        print("classificador: nenhum (usando so as regras)", file=sys.stderr)

    mclf_path = (
        Path(args.motion_classifier)
        if args.motion_classifier
        else Path(args.models) / "dactylology_motion_clf.npz"
    )
    motion_classifier = LetterClassifier.load(mclf_path) if mclf_path.exists() else None
    if motion_classifier is not None:
        print(f"classificador de movimento: {mclf_path} ({len(motion_classifier.classes)} letras)")
    return classifier, motion_classifier


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    cap, erro = _open_capture(args)
    if cap is None:
        print(erro, file=sys.stderr)
        return 1

    tracker = HandTracker(args.models, max_hands=args.max_hands, palm_every=args.palm_every)
    tuning = Tuning.load()
    builder = PhraseBuilder(hold_frames=args.hold, min_score=tuning.min_score,
                            vote_margin=tuning.vote_margin)
    histories: list[HandHistory] = []  # HandHistory da(s) mao(s) vista(s) recentemente
    history: list[str] = []  # frases salvas (ENTER), para o overlay

    hud = Hud(get_theme(args.theme))
    state = HudState(history=history)

    classifier, motion_classifier = _setup_models(args)

    speaker = Speaker()
    if args.tts and not speaker.available:
        print(
            "TTS indisponivel: instale espeak-ng (apt install espeak-ng) "
            "ou espeak, ou rode sem --tts",
            file=sys.stderr,
        )

    miss_log = MissLogger(Path(args.log_misses)) if args.log_misses else None

    prev = time.time()
    fps = 0.0
    window_ready = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.source is None:
                frame = cv2.flip(frame, 1)  # espelho: movementos como no espelho
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
            prev = now

            hands = tracker.process(frame)

            guess = None
            hand = hands[0] if hands else None
            if hand is not None:
                # usa a mao mais confiavel, pela ordem de presenca; casa com
                # o historico anterior pela distancia do centro
                best = _match_history(histories, hand.center()[:2])
                best.push(hand, now)
                histories = [h for h in histories if h is not best]
                histories.insert(0, best)
                del histories[2:]  # memoria curta: mao ativa + a anterior
                guess = recognise(
                    hand, best, classifier=classifier, motion_classifier=motion_classifier
                )
            antes = len(builder.text)
            phrase = builder.push(guess)
            if miss_log is not None:
                miss_log.frame(guess, hand, now)
                if len(builder.text) > antes and builder.text:
                    miss_log.aceitou(builder.text[-1])
            if not args.no_gui:
                state.hands = hands
                state.phrase = phrase
                state.fps = fps
                state.hold_progress = builder.hold_progress
                state.hold_total = builder.hold_frames
                state.min_score = tuning.min_score
                state.vote_margin = tuning.vote_margin
                state.locked = builder.locked
                display = hud.render(frame, state)

                if not window_ready:
                    _init_window(args, display)
                    window_ready = True
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                elif key == ord(" "):
                    antes_espaco = len(builder.text)
                    builder.confirm()  # confirma a letra em leitura
                    # a confirmacao manual tambem e uma leitura: se o usuario
                    # apagar logo depois, o contexto dela vai para os misses
                    if miss_log is not None and len(builder.text) > antes_espaco:
                        miss_log.aceitou(builder.text[-1])
                elif key in (ord("b"), ord("B")):
                    if miss_log is not None:
                        letra = miss_log.rejeitou(builder.text)
                        if letra:
                            hud.notify(f"leitura de '{letra}' gravada em {args.log_misses}")
                    builder.backspace()
                elif key in (ord("c"), ord("C")):
                    builder.reset()
                elif key == 13:  # ENTER: guarda a frase no historico
                    if builder.text.strip():
                        salva = builder.text.strip()
                        history.append(salva)
                        hud.notify("frase salva no histórico")
                        if args.tts:
                            speaker.say(salva)
                        builder.reset()
                    else:
                        hud.notify("nada para salvar")
                elif key in (ord("s"), ord("S")):
                    if speaker.say(builder.text):
                        hud.notify("falando...")
                    else:
                        hud.notify("sem espeak-ng: instale para ouvir a frase")
                elif key in _TUNING_KEYS:
                    _apply_tuning_key(key, tuning, builder, hud)
                elif key in (ord("h"), ord("H")):
                    state.overlay = "" if state.overlay == "history" else "history"
                elif key in (ord("t"), ord("T")):
                    theme = hud.toggle_theme()
                    hud.notify(f"tema {theme.name}")
                elif key == ord("?") or key == ord("/"):
                    state.overlay = "" if state.overlay == "help" else "help"
            elif guess:
                print(f"letra={guess} maos={len(hands)} frase={builder.text!r}")
            elif hands:
                print(f"sem letra confiavel maos={len(hands)} frase={builder.text!r}")
    finally:
        cap.release()
        tracker.close()
        if not args.no_gui:
            cv2.destroyAllWindows()
    print("frase final:", builder.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
