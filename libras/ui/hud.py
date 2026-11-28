"""HUD de vidro sobre o video, no estilo moderno limpo.

O desenho usa paineis de vidro arredondados (cantos suaves, contorno de 1
px, veu semitransparente), chips de status com um ponto pulsante e uma
barra inferior unificada: o chip da letra em leitura, a frase grande e um
medidor de confianca na rotacao temporal. Sem moldura sci-fi: so a caixa da
mao marca os cantos; o resto sao superficies com cantos arredondados.

Tudo e desenhado direto no frame (BGR, uint8). Os paineis arredondados
saem de tiles RGBA montados com Pillow (a mesma infraestrutura do texto).
Este projeto escreve os comentarios sem acentos, como no resto do codigo.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .theme import DARK, Theme, font_size, toggle

MARGIN = 26
FONT_ROLES = ("mono", "mono_medium", "label", "label_light", "sans_bold")

# ligacoes do esqueleto: do pulso aos MCPs e cada cadeia de dedo
BONES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (5, 9),
    (9, 13),
    (13, 17),
)
TIPS = (4, 8, 12, 16, 20)


# --- utilidades -------------------------------------------------------------


def _scale(width: int) -> float:
    """Fator de escala da interface pela largura do frame."""
    return max(0.60, min(1.20, width / 1280.0))


def _ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _mix(a, b, t: float):
    """Interpola duas cores RGB (para destaques que pulsam)."""
    return tuple(int(round(x * (1.0 - t) + y * t)) for x, y in zip(a, b, strict=False))


# --- estado -----------------------------------------------------------------


@dataclass
class HudState:
    """O que o HUD precisa saber a cada quadro."""

    hands: list = field(default_factory=list)
    phrase: object = None
    fps: float = 0.0
    hold_progress: float = 0.0
    hold_total: float = 1.0
    history: list = field(default_factory=list)
    overlay: str = ""  # "", "help" ou "history"
    # ajustes de tuning (+ / - / [ / ]): None esconde o chip da barra superior
    min_score: float | None = None
    vote_margin: float | None = None
    locked: bool = False  # corrida travada: soltar a pose para repetir


class Hud:
    """Camada de interface sobre o video.

    Guarda o tema, o cache de tiles de texto e o estado das animacoes entre
    quadros. `render` altera o frame recebido e o devolve.
    """

    def __init__(self, theme: Theme = DARK):
        self.theme = theme
        self._t = 0.0
        self._last_t: float | None = None
        self._letter: str | None = None
        self._letter_at = -10.0
        self._toast = ""
        self._toast_at = -10.0
        self._last_len = 0  # len da frase no quadro anterior: cresceu = commit
        self._commit_at = -10.0  # instante do ultimo caractere que entrou na frase
        # tiles de texto ja rasterizados: os rotulos e a marca se repetem muito
        # entre quadros, so a frase muda
        self._text_cache: dict = {}

    # --- tema e avisos ---

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme

    def toggle_theme(self) -> Theme:
        self.theme = toggle(self.theme)
        return self.theme

    def notify(self, text: str) -> None:
        """Mostra um aviso temporario no rodape."""
        self._toast = text
        self._toast_at = self._t

    # --- loop ---

    def render(self, frame: np.ndarray, state: HudState) -> np.ndarray:
        """Desenha o HUD por cima do frame e o devolve."""
        now = time.time()
        dt = 0.033 if self._last_t is None else min(0.1, max(0.0, now - self._last_t))
        self._last_t = now
        self._t += dt

        phrase = state.phrase
        current = getattr(phrase, "current", None)
        if current != self._letter:
            self._letter = current
            self._letter_at = self._t

        # commit: a frase cresceu desde o quadro passado (letra ou espaco).
        # marca o instante para o flash do chip; apagar (B) encolhe e nao acende
        text_now = (getattr(phrase, "text", "") or "") if phrase else ""
        if len(text_now) > self._last_len:
            self._commit_at = self._t
        self._last_len = len(text_now)

        h, w = frame.shape[:2]
        self._skeleton(frame, state.hands)
        self._topbar(frame, w, h, state)
        self._bottombar(frame, w, h, state)
        if not state.hands and not state.overlay:
            self._idle(frame, w, h)
        self._overlay(frame, w, h, state)
        self._toast_pill(frame, w, h)
        return frame

    # --- texto ---------------------------------------------------------------

    def _font(self, role: str, size: int):
        return font_size(role, max(9, int(round(size))))

    def _fonts(self, width: int) -> dict:
        """Conjunto de fontes do quadro, escalado pela largura da janela."""
        s = _scale(width)
        return {
            "label": self._font("label", 12 * s),
            "tiny": self._font("label_light", 11 * s),
            "mark": self._font("mono", 15 * s),
            "letter": self._font("mono", 46 * s),
            "phrase": self._font("mono", 40 * s),
            "body": self._font("label", 14 * s),
            "key": self._font("mono_medium", 12 * s),
            "h2": self._font("label", 22 * s),
        }

    def _text(
        self,
        frame,
        x: float,
        y: float,
        text: str,
        font,
        color,
        alpha: int = 255,
        align: str = "left",
        tracking: float = 0.0,
    ) -> float:
        """Escreve texto com fonte real e devolve a largura usada.

        O tile rasterizado fica em cache: rotulos e a marca se repetem muito
        entre quadros, e redesenhar a fonte a cada quadro seria desperdicio.
        """
        if not text or font is None:
            return 0.0
        # tiles entram direto no frame BGR: a cor e rasterizada em BGR, nao
        # em RGB, senao os canais trocados viram o ciano em laranja na tela
        fill = (*self.theme.bgr(color), int(max(0, min(255, alpha))))
        key = (text, id(font), fill, round(float(tracking), 2))
        hit = self._text_cache.get(key)
        if hit is not None:
            tile, width, ox, oy = hit
            # toca o item: o dict guarda a ordem de uso, e os tiles quentes
            # (rotulos fixos, que se repetem todo quadro) nao podem cair
            self._text_cache[key] = self._text_cache.pop(key)
        else:
            if tracking:
                width = sum(font.getlength(c) for c in text) + tracking * (len(text) - 1)
            else:
                width = font.getlength(text)
            asc, desc = font.getmetrics()
            pad = 4
            tw = max(1, int(math.ceil(width)) + 2 * pad)
            th = max(1, asc + desc + 2 * pad)
            from PIL import Image, ImageDraw

            tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            d = ImageDraw.Draw(tile)
            if tracking:
                cx = float(pad)
                for ch in text:
                    d.text((cx, pad), ch, font=font, fill=fill)
                    cx += font.getlength(ch) + tracking
            else:
                d.text((pad, pad), text, font=font, fill=fill)
            ox, oy = pad, pad
            if len(self._text_cache) > 512:
                # LRU simples: em vez de limpar tudo aos 512 itens (o que
                # re-rasterizaria ate os rotulos fixos do proximo quadro),
                # evicta os mais antigos e preserva os quentes
                excedente = len(self._text_cache) - 384
                for antigo in list(self._text_cache)[:excedente]:
                    self._text_cache.pop(antigo, None)
            self._text_cache[key] = (tile, float(width), ox, oy)

        if align == "center":
            px = x - width / 2.0
        elif align == "right":
            px = x - width
        else:
            px = x
        self._paste(frame, tile, px - ox, y - oy)
        return float(width)

    def _paste(self, frame, tile, x: float, y: float) -> None:
        """Compoe um tile RGBA no frame, com alpha blend."""
        tw, th = tile.size
        fh, fw = frame.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        x0, y0 = max(0, ix), max(0, iy)
        x1, y1 = min(fw, ix + tw), min(fh, iy + th)
        if x1 <= x0 or y1 <= y0:
            return
        crop = tile.crop((x0 - ix, y0 - iy, x0 - ix + (x1 - x0), y0 - iy + (y1 - y0)))
        t = np.asarray(crop, np.float32)
        region = frame[y0:y1, x0:x1].astype(np.float32)
        a = t[:, :, 3:4] / 255.0
        out = region * (1.0 - a) + t[:, :, :3] * a
        frame[y0:y1, x0:x1] = out.astype(np.uint8)

    def _text_w(self, font, text: str, tracking: float = 0.0) -> float:
        if not text or font is None:
            return 0.0
        if tracking:
            return sum(font.getlength(c) for c in text) + tracking * (len(text) - 1)
        return font.getlength(text)

    def _fit_size(self, text: str, max_w: float, hi: int, lo: int, role: str = "mono") -> int:
        """Maior tamanho de fonte em que o texto cabe na largura."""
        size = hi
        while size > lo:
            f = self._font(role, size)
            if f is not None and f.getlength(text) <= max_w:
                return size
            size -= 2
        return lo

    # --- primitivas de desenho ----------------------------------------------

    def _glow(self, frame, cx: float, cy: float, radius: float, color, strength: float) -> None:
        """Halo radial aditivo, em baixa resolucao (e so uma mancha suave)."""
        if strength <= 0 or radius <= 1:
            return
        h, w = frame.shape[:2]
        x0, y0 = max(0, int(cx - radius)), max(0, int(cy - radius))
        x1, y1 = min(w, int(cx + radius) + 1), min(h, int(cy + radius) + 1)
        if x1 <= x0 or y1 <= y0:
            return
        q = 3
        sw, sh = max(1, (x1 - x0) // q), max(1, (y1 - y0) // q)
        yy, xx = np.mgrid[0:sh, 0:sw]
        gx = (cx - x0) / q
        gy = (cy - y0) / q
        d = np.hypot(xx - gx, yy - gy) / max(radius / q, 1e-6)
        g = (np.clip(1.0 - d, 0.0, 1.0) ** 2)[:, :, None] * strength
        region = cv2.resize(frame[y0:y1, x0:x1], (sw, sh), interpolation=cv2.INTER_LINEAR).astype(
            np.float32
        )
        region += np.asarray(self.theme.bgr(color), np.float32)[None, None, :] * g
        out = cv2.resize(region, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
        frame[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)

    def _rrect(
        self,
        frame,
        x: float,
        y: float,
        w: float,
        h: float,
        radius: float,
        fill=None,
        fill_alpha: float = 0.0,
        outline=None,
        outline_alpha: float = 0.0,
        outline_width: int = 1,
    ) -> tuple:
        """Retangulo arredondado em tile RGBA: vidro com canto suave.

        Devolve o rect (x, y, w, h) para quem precise posicionar conteudo
        dentro; o desenho em si fica num tile que entra pelo `_paste`.
        """
        ix, iy, iw, ih = int(round(x)), int(round(y)), int(round(w)), int(round(h))
        if iw <= 0 or ih <= 0:
            return (ix, iy, iw, ih)
        rr = max(0, min(int(round(radius)), iw // 2, ih // 2))
        from PIL import Image, ImageDraw

        tile = Image.new("RGBA", (iw, ih), (0, 0, 0, 0))
        d = ImageDraw.Draw(tile)
        # tile colado 1:1 no frame BGR: mesma correcao de canais do texto
        box = (0, 0, iw - 1, ih - 1)
        if fill is not None and fill_alpha > 0:
            d.rounded_rectangle(box, rr, fill=(*self.theme.bgr(fill), int(255 * fill_alpha)))
        if outline is not None and outline_alpha > 0:
            ow = max(1, int(outline_width))
            inner = (ow // 2, ow // 2, iw - 1 - ow // 2, ih - 1 - ow // 2)
            d.rounded_rectangle(
                inner,
                max(0, rr - ow // 2),
                outline=(*self.theme.bgr(outline), int(255 * outline_alpha)),
                width=ow,
            )
        self._paste(frame, tile, ix, iy)
        return (ix, iy, iw, ih)

    def _dot(self, frame, cx: float, cy: float, radius: float, color, alpha: float = 1.0) -> None:
        """Ponto solido com halo, para chips de status."""
        cv2.circle(
            frame,
            (int(round(cx)), int(round(cy))),
            max(1, int(round(radius))),
            self.theme.bgr(color),
            -1,
            lineType=cv2.LINE_AA,
        )
        if alpha > 0.2:
            self._glow(frame, cx, cy, radius * 2.4, color, self.theme.glow * alpha * 0.5)

    def _brackets(
        self, frame, x0, y0, x1, y1, size: float, color, alpha: float, thickness: int = 1
    ) -> None:
        """Cantos em 'L': marca a area sem fechar o retangulo."""
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        c = self.theme.bgr(color)
        over = cv2.LINE_AA
        for px, py, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(frame, (px, py), (px + int(sx * size), py), c, thickness, over)
            cv2.line(frame, (px, py), (px, py + int(sy * size)), c, thickness, over)

    # --- esqueleto da mao ----------------------------------------------------

    def _skeleton(self, frame, hands: list) -> None:
        """Ossos, juntas e pontas da mao, com um halo nas pontas."""
        if not hands:
            return
        th = self.theme
        fh, fw = frame.shape[:2]
        for hand in hands:
            px = hand.landmarks[:, :2] * np.array([fw, fh])
            pts = px.astype(int)
            pad = 46
            x0 = max(0, int(px[:, 0].min()) - pad)
            y0 = max(0, int(px[:, 1].min()) - pad)
            x1 = min(fw, int(px[:, 0].max()) + pad)
            y1 = min(fh, int(px[:, 1].max()) + pad)
            if x1 <= x0 or y1 <= y0:
                continue
            sub = frame[y0:y1, x0:x1]
            local = pts - np.array([x0, y0])

            # halo das pontas, em baixa resolucao
            gh, gw = sub.shape[:2]
            gq = 4
            gs = cv2.resize(
                sub, (max(1, gw // gq), max(1, gh // gq)), interpolation=cv2.INTER_LINEAR
            )
            tip_col = self.theme.bgr(th.tip)
            for i in TIPS:
                cv2.circle(
                    gs,
                    (int(local[i][0] // gq), int(local[i][1] // gq)),
                    max(1, 12 // gq),
                    tip_col,
                    -1,
                    lineType=cv2.LINE_AA,
                )
            gs = cv2.GaussianBlur(gs, (0, 0), 8.0 / gq)
            gs = cv2.resize(gs, (gw, gh), interpolation=cv2.INTER_LINEAR)
            cv2.addWeighted(gs, 0.35 * (0.6 + self.theme.glow), sub, 1.0, 0, dst=sub)

            layer = sub.copy()
            for a, b in BONES:
                cv2.line(
                    layer,
                    tuple(local[a]),
                    tuple(local[b]),
                    self.theme.bgr(th.bone),
                    2,
                    lineType=cv2.LINE_AA,
                )
            cv2.addWeighted(layer, th.bone_alpha, sub, 1.0 - th.bone_alpha, 0, dst=sub)

            for i in range(1, 21):
                r = 3 if i in TIPS else 2
                cv2.circle(
                    sub, tuple(local[i]), r, self.theme.bgr(th.joint), -1, lineType=cv2.LINE_AA
                )
            for i in TIPS:
                cv2.circle(
                    sub, tuple(local[i]), 5, self.theme.bgr(th.tip), -1, lineType=cv2.LINE_AA
                )
                cv2.circle(sub, tuple(local[i]), 2, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            # pulso em anel: marca onde a mao comeca
            cv2.circle(sub, tuple(local[0]), 9, self.theme.bgr(th.primary), 1, lineType=cv2.LINE_AA)
            self._glow(frame, pts[0][0], pts[0][1], 26, th.primary, self.theme.glow * 0.6)

            bx = [int(v) for v in hand.box]
            self._brackets(
                frame, bx[0], bx[1], bx[2], bx[3], 18, th.primary, self.theme.line_alpha * 0.9
            )

    # --- barra superior ------------------------------------------------------

    def _topbar(self, frame, w: int, h: int, state: HudState) -> None:
        """Barra de vidro no topo: marca a esquerda, status a direita."""
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        m = int(MARGIN * sc)

        # marca: ponto pulsante + nome, em um chip de vidro
        pulse = 0.5 + 0.5 * math.sin(self._t * 2.0)
        level = round(pulse * 8) / 8.0
        brand = "LIBRAS → PORTUGUÊS"
        brand_w = self._text_w(fonts["mark"], brand, 2.0) + 50 * sc
        self._rrect(
            frame,
            m,
            m,
            brand_w,
            40 * sc,
            20 * sc,
            fill=th.bg,
            fill_alpha=th.glass_alpha * 0.7,
            outline=th.border,
            outline_alpha=th.border_alpha,
        )
        self._dot(frame, m + 22 * sc, m + 24 * sc, 4.5 * sc, th.primary, alpha=0.4 + 0.6 * level)
        self._text(frame, m + 36 * sc, m + 12 * sc, brand, fonts["mark"], th.text, tracking=2.0)

        # status: ponto verde se reconhecendo, ciano se aguardando
        n = len(state.hands)
        status = "RECONHECENDO" if n else "AGUARDANDO"
        col = th.success if n else th.accent
        label = status if w < 900 else f"{status}  ·  {state.fps:4.1f} FPS"
        pill_w = self._text_w(fonts["tiny"], label, 2.0) + 30 * sc + 44 * sc
        px = w - m - pill_w
        self._rrect(
            frame,
            px,
            m,
            pill_w,
            40 * sc,
            20 * sc,
            fill=th.bg,
            fill_alpha=th.glass_alpha * 0.7,
            outline=th.border,
            outline_alpha=th.border_alpha,
        )
        self._dot(frame, px + 16 * sc, m + 24 * sc, 4.0 * sc, col, alpha=0.9)
        self._text(
            frame,
            px + 28 * sc,
            m + 12 * sc,
            label,
            fonts["tiny"],
            th.text_dim,
            tracking=1.6,
        )

        # ajustes de tuning fixos no centro: o piso e a margem sao invisiveis
        # fora do toast fugaz dos atalhos + / - / [ / ] -- aqui eles ficam
        # sempre legiveis (ou escondidos quando a janela e apertada)
        if state.min_score is None or state.vote_margin is None or w < 900:
            return
        tuning = f"PISO {state.min_score:.2f}   MARGEM {state.vote_margin:.2f}"
        tuning_w = self._text_w(fonts["tiny"], tuning, 1.6) + 30 * sc
        tuning_x0 = m + brand_w + 28 * sc
        tuning_x1 = px - 28 * sc
        if tuning_w > tuning_x1 - tuning_x0:
            return
        tx = (tuning_x0 + tuning_x1) / 2 - tuning_w / 2
        self._rrect(
            frame,
            tx,
            m,
            tuning_w,
            40 * sc,
            20 * sc,
            fill=th.bg,
            fill_alpha=th.glass_alpha * 0.55,
            outline=th.border,
            outline_alpha=th.border_alpha * 0.7,
        )
        self._text(
            frame,
            tx + 15 * sc,
            m + 14 * sc,
            tuning,
            fonts["tiny"],
            th.text_dim,
            tracking=1.6,
        )

    # --- barra inferior ------------------------------------------------------

    def _bottombar(self, frame, w: int, h: int, state: HudState) -> None:
        """Painel de vidro embaixo: chip da letra, frase e confianca.

        Uma so superficie organizada em tres colunas: o chip mostra a letra
        em leitura com a barra de permanencia na borda inferior; o centro
        tem a frase com o caret; a direita, um medidor da confianca da
        votacao. Sobre o video, e um veu arredondado que da contraste em
        qualquer fundo.
        """
        phrase = state.phrase
        text = (getattr(phrase, "text", "") or "") if phrase else ""
        current = getattr(phrase, "current", None) if phrase else None
        confidence = float(getattr(phrase, "confidence", 0.0) or 0.0)
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        m = int(MARGIN * sc)

        bar_h = 96 * sc
        x0, y0, bw, bh = self._rrect(
            frame,
            m,
            h - m - bar_h,
            w - 2 * m,
            bar_h,
            24 * sc,
            fill=th.bg,
            fill_alpha=th.glass_alpha,
            outline=th.border,
            outline_alpha=th.border_alpha,
        )
        del bh

        # --- coluna 1: chip da letra ---
        # 64*scale de chip + 4 de folga + 5 de barra de permanencia cabem na
        # altura da barra com respiro em cima e embaixo
        chip = 64 * sc
        ccy = y0 + 10 * sc + chip / 2
        ccx = x0 + 12 * sc + chip / 2
        anim = _ease_out((self._t - self._letter_at) / 0.25)
        # flash de commit: a frase acabou de crescer, o chip pulsa em verde
        # e o halo se apaga em ~0.4 s -- a letra "entrou", nao apareceu
        just = self._t - self._commit_at
        flash = _ease_out(min(1.0, max(0.0, just / 0.4))) if 0.0 <= just < 0.4 else 0.0
        ring = th.primary
        if current and flash > 0.0:
            ring = _mix(th.primary, th.success, 1.0 - flash)
            self._glow(frame, ccx, ccy, chip * (0.75 + 0.55 * flash), th.success,
                       0.5 * (1.0 - flash))
        self._rrect(
            frame,
            ccx - chip / 2,
            ccy - chip / 2,
            chip,
            chip,
            18 * sc,
            fill=th.surface,
            fill_alpha=0.9,
            outline=ring if current else th.border,
            outline_alpha=(0.85 * (0.5 + 0.5 * anim)) if current else th.border_alpha,
            outline_width=2 if current else 1,
        )
        lf = fonts["letter"]
        asc, desc = lf.getmetrics()
        ly = ccy - chip / 2 + (chip - (asc + desc)) / 2
        if current:
            self._text(frame, ccx, ly, current, lf, th.text, align="center")
        else:
            self._text(frame, ccx, ly, "-", lf, th.text_faint, align="center")
        frac = 0.0
        if state.hold_total > 0:
            frac = max(0.0, min(1.0, state.hold_progress / state.hold_total))
        pill_y = ccy + chip / 2 + 5 * sc
        self._rrect(
            frame, ccx - chip / 2, pill_y, chip, 5 * sc, 2.5 * sc, fill=th.border, fill_alpha=0.5
        )
        if frac > 0:
            self._rrect(
                frame,
                ccx - chip / 2,
                pill_y,
                chip * frac,
                5 * sc,
                2.5 * sc,
                fill=th.primary,
                fill_alpha=0.95,
            )

        # --- coluna 2: frase ---
        sx = x0 + 24 * sc + chip
        mx = x0 + bw - 16 * sc - 170 * sc
        max_w = mx - sx
        shown = text + (current or "")
        size = self._fit_size(shown, max_w, int(40 * sc), int(24 * sc))
        f = fonts["phrase"] if abs(size - fonts["phrase"].size) < 1 else self._font("mono", size)
        ascent = f.getmetrics()[0]
        base = y0 + bar_h / 2 - ascent / 2 + 4 * sc
        if shown.strip():
            self._text(frame, sx, base, text, f, th.text)
            tail = sx + self._text_w(f, text)
            if current:
                self._text(frame, tail, base, current, f, th.primary)
                caret = tail + self._text_w(f, current) + 3 * sc
                blink = 0.5 + 0.5 * math.sin(self._t * 3.2)
                level = round(blink * 12) / 12.0
                self._text(frame, caret, base, "▌", f, th.primary, alpha=int(90 + 165 * level))
            # corrida travada: a pose foi aceita e so libera quando a mao sair
            if state.locked:
                hint = "· solte a pose para repetir"
                hint_f = fonts["tiny"]
                hint_w = self._text_w(hint_f, hint, 1.0)
                hx = (caret if current else tail) + 14 * sc
                if hx + hint_w <= mx:
                    asc_hint = hint_f.getmetrics()[0]
                    self._text(
                        frame, hx, base + ascent - asc_hint, hint, hint_f,
                        th.text_faint, tracking=1.0,
                    )
        else:
            self._text(frame, sx, base, "mostre uma letra à câmera", fonts["body"], th.text_faint)

        # --- coluna 3: confianca / corrida de votos ---
        votes = list(getattr(phrase, "votes", []) or []) if phrase else []
        self._meter(
            frame, x0 + bw - 12 * sc - 170 * sc, y0, bar_h, w, confidence, bool(current), votes
        )

    def _meter(
        self,
        frame,
        x: float,
        y: float,
        bar_h: float,
        w: int,
        confidence: float,
        live: bool,
        votes: list | None = None,
    ) -> None:
        """Confianca da votacao sozinha ou corrida entre candidatos.

        Com um candidato so a rotulo + trilha arredondada bastam; com dois
        ou mais (poses ambiguas D/L, U/V, B/C) a votacao entre as letras e
        mais honesta em lanes do que em um numero unico.

        O rotulo quantiza em passos de 5%: sem isso o texto mudaria por
        quadro e o cache de tiles nunca acertaria.
        """
        if votes and len(votes) >= 2:
            self._vote_race(frame, x, y, bar_h, w, votes, confidence)
            return
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        track_w = 150 * sc

        pct = 0 if not live else int(round(confidence * 20)) * 5
        label = f"{pct}%"
        col = (
            th.success if confidence >= 0.75 else (th.primary if confidence >= 0.45 else th.accent)
        )
        self._text(
            frame, x, y + bar_h * 0.24, "CONFIANÇA", fonts["tiny"], th.text_faint, tracking=2.0
        )
        self._text(frame, x, y + bar_h * 0.52, label, fonts["mark"], th.text)
        track_y = y + bar_h * 0.86
        self._rrect(frame, x, track_y, track_w, 6 * sc, 3 * sc, fill=th.border, fill_alpha=0.45)
        if live and confidence > 0:
            self._rrect(
                frame,
                x,
                track_y,
                track_w * confidence,
                6 * sc,
                3 * sc,
                fill=col,
                fill_alpha=0.95,
            )

    def _vote_race(
        self, frame, x: float, y: float, bar_h: float, w: int, votes: list, confidence: float
    ) -> None:
        """Lanes da votacao: cada candidato com o peso que ja acumulou.

        As larguras sao relacoes entre os pesos das lanes exibidas, o
        que torna a vantagem do lider direta de ler. O rotulo do percentil
        quantiza em passos de 5% para o cache de texto bater.
        """
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        track_w = 150 * sc
        rows = list(votes[:3])
        total = sum(weight for _nome, weight in rows) or 1.0
        col0 = (
            th.success if confidence >= 0.75 else (th.primary if confidence >= 0.45 else th.accent)
        )

        self._text(
            frame, x, y + bar_h * 0.12, "VOTAÇÃO", fonts["tiny"], th.text_faint, tracking=2.0
        )
        n = len(rows)
        lane_top, lane_bottom = bar_h * 0.40, bar_h * 0.78
        ys = (
            [lane_top + (lane_bottom - lane_top) * (i / (n - 1)) for i in range(n)]
            if n > 1
            else [(lane_top + lane_bottom) / 2]
        )
        for i, (nome, weight) in enumerate(rows):
            ry = y + ys[i]
            lead = i == 0
            nome_col = th.text if lead else th.text_dim
            self._text(frame, x, ry - 5 * sc, nome, fonts["mark"], nome_col)
            lx = x + 22 * sc
            lw = track_w - 22 * sc - (36 * sc if lead else 0)
            ty = ry - 2 * sc
            self._rrect(frame, lx, ty, lw, 5 * sc, 2.5 * sc, fill=th.border, fill_alpha=0.40)
            frac = max(0.0, min(1.0, weight / total))
            if frac > 0:
                self._rrect(
                    frame,
                    lx,
                    ty,
                    max(lw * frac, 5 * sc),
                    5 * sc,
                    2.5 * sc,
                    fill=col0 if lead else th.joint,
                    fill_alpha=0.90 if lead else 0.70,
                )
            if lead:
                pct = int(round(confidence * 20)) * 5
                self._text(
                    frame, x + track_w, ry - 5 * sc, f"{pct}%", fonts["mark"], col0, align="right"
                )

    # --- estado ocioso -------------------------------------------------------

    def _idle(self, frame, w: int, h: int) -> None:
        """Estado vazio: reticula pulsante no centro + instrucao."""
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        pulse = 0.5 + 0.5 * math.sin(self._t * 1.6)
        # quantiza a pulsacao: sem isso a cor muda a cada quadro e o cache de
        # texto nunca acerta (rasterizar fonte por quadro e caro)
        level = round(pulse * 8) / 8.0

        cx, cy = w / 2, h * 0.42
        self._glow(frame, cx, cy, 46 * sc, th.primary, self.theme.glow * (0.4 + 0.6 * level))
        self._dot(frame, cx, cy, 7 * sc, th.primary, alpha=0.5 + 0.5 * level)
        r = 30 * sc
        cv2.circle(
            frame, (int(cx), int(cy)), int(r), self.theme.bgr(th.primary), 1, lineType=cv2.LINE_AA
        )
        self._text(
            frame,
            cx,
            cy + r + 22 * sc,
            "POSICIONE A MÃO NA CÂMERA",
            fonts["body"],
            _mix(th.text_faint, th.text, 0.6 * level),
            align="center",
            tracking=3.0,
        )

    # --- overlays ------------------------------------------------------------

    def _overlay(self, frame, w: int, h: int, state: HudState) -> None:
        if not state.overlay:
            return
        sc = _scale(w)
        m = int(MARGIN * sc)
        # o painel termina um respiro acima da barra inferior, para nunca
        # encostar nela (lamina sobre lamina fica sujo)
        bottom = h - m - 96 * sc - 12 * sc
        panel = (m + 40 * sc, m + 64 * sc, w - 2 * m - 80 * sc, bottom - (m + 64 * sc))
        self._panel_bg(frame, panel, w)
        if state.overlay == "help":
            self._help(frame, panel, w)
        elif state.overlay == "history":
            self._history(frame, panel, w, state.history)

    def _panel_bg(self, frame, rect, w: int) -> None:
        """Painel de vidro arredondado: veu solido + contorno suave."""
        x, y, cw, ch = [int(v) for v in rect]
        self._rrect(
            frame,
            x,
            y,
            cw,
            ch,
            min(90, 20 * _scale(cw)),
            fill=self.theme.bg,
            fill_alpha=0.90,
            outline=self.theme.border,
            outline_alpha=self.theme.border_alpha,
        )

    def _help(self, frame, rect, w: int) -> None:
        x, y, cw, ch = [int(v) for v in rect]
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        rows = [
            ("ESPAÇO", "confirmar a letra em leitura"),
            ("B", "apagar o último caractere"),
            ("C", "limpar a frase"),
            ("ENTER", "salvar a frase no histórico"),
            ("S", "falar a frase (tts local)"),
            ("+ / -", "piso de confiança"),
            ("[ / ]", "margem de votos"),
            ("H", "abrir o histórico"),
            ("T", "alternar tema claro/escuro"),
            ("?  /", "abrir esta ajuda"),
            ("Q / ESC", "sair"),
        ]
        self._text(frame, x + 26 * sc, y + 22 * sc, "ATALHOS", fonts["h2"], th.text, tracking=3.0)
        self._text(
            frame,
            x + 26 * sc,
            y + 58 * sc,
            "letras entram sozinhas após a pose se manter",
            fonts["tiny"],
            th.text_faint,
            tracking=1.0,
        )
        self._hline(
            frame, x + 26 * sc, y + 82 * sc, x + cw - 26 * sc, th.border, th.line_alpha * 0.6
        )

        row_y = y + 100 * sc
        step = min(34 * sc, max(18.0, (ch - 130 * sc) / len(rows)))
        key_w = 96 * sc
        for i, (keys, desc) in enumerate(rows):
            ry = row_y + i * step
            self._keycap(frame, x + 26 * sc, ry - 6 * sc, key_w, 22 * sc, keys)
            self._text(frame, x + 26 * sc + key_w + 18 * sc, ry, desc, fonts["body"], th.text_dim)

    def _history(self, frame, rect, w: int, items: list) -> None:
        x, y, cw, ch = [int(v) for v in rect]
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        self._text(frame, x + 26 * sc, y + 24 * sc, "HISTÓRICO", fonts["h2"], th.text, tracking=3.0)
        self._hline(
            frame, x + 26 * sc, y + 60 * sc, x + cw - 26 * sc, th.border, th.line_alpha * 0.6
        )
        if not items:
            self._text(
                frame, x + 26 * sc, y + 84 * sc, "nenhuma frase salva", fonts["body"], th.text_faint
            )
            return
        row_y = y + 84 * sc
        step = min(40 * sc, max(20.0, (ch - 110 * sc) / max(1, len(items))))
        for i, item in enumerate(items[-10:]):
            ry = row_y + i * step
            num = f"{i + 1:02d}"
            pill = self._text_w(fonts["key"], num) + 18 * sc
            self._rrect(
                frame,
                x + 26 * sc,
                ry - 8 * sc,
                pill,
                24 * sc,
                12 * sc,
                fill=th.surface,
                fill_alpha=0.9,
                outline=th.border,
                outline_alpha=th.border_alpha,
            )
            self._text(
                frame,
                x + 26 * sc + pill / 2,
                ry - 4 * sc,
                num,
                fonts["key"],
                th.primary,
                align="center",
                tracking=1.0,
            )
            self._text(frame, x + 26 * sc + pill + 18 * sc, ry, item, fonts["phrase"], th.text)

    def _keycap(self, frame, x, y, w, h, text: str) -> None:
        """Tecla em um chip arredondado, estilo teclado moderno."""
        x, y, w, h = int(x), int(y), int(w), int(h)
        th = self.theme
        self._rrect(
            frame,
            x,
            y,
            w,
            h,
            min(24, h / 2),
            fill=th.surface,
            fill_alpha=0.92,
            outline=th.border,
            outline_alpha=th.border_alpha,
        )
        f = self._font("mono_medium", h * 0.58)
        self._text(frame, x + w / 2, y + h * 0.18, text, f, th.text_dim, align="center")

    # --- rodape --------------------------------------------------------------

    def _toast_pill(self, frame, w: int, h: int) -> None:
        """Aviso rapido: pill arredondada no centro do rodape."""
        if not self._toast:
            return
        age = self._t - self._toast_at
        if age > 2.4:
            return
        alpha = 1.0 if age < 1.8 else max(0.0, 1.0 - (age - 1.8) / 0.6)
        sc = _scale(w)
        fonts = self._fonts(w)
        th = self.theme
        text = self._toast
        fw = self._text_w(fonts["body"], text)
        pw = fw + 52 * sc
        ph = 36 * sc
        x = (w - pw) / 2
        y = h - int(MARGIN * sc) - 96 * sc - 12 * sc
        self._rrect(
            frame,
            x,
            y,
            pw,
            ph,
            ph / 2,
            fill=th.surface,
            fill_alpha=0.94 * alpha,
            outline=th.primary,
            outline_alpha=0.35 * alpha,
        )
        self._dot(frame, x + 18 * sc, y + ph / 2, 3.5 * sc, th.primary, alpha=alpha)
        self._text(
            frame,
            x + 30 * sc,
            y + (ph - 16 * sc) / 2,
            text,
            fonts["body"],
            th.text,
            alpha=int(255 * alpha),
        )

    # --- linha ---------------------------------------------------------------

    def _hline(self, frame, x0, y, x1, color, alpha: float) -> None:
        """Linha horizontal de 1 px, misturada com o fundo."""
        y = int(max(0, min(frame.shape[0] - 1, y)))
        x0, x1 = int(max(0, x0)), int(min(frame.shape[1], x1))
        if x1 <= x0:
            return
        col = np.asarray(self.theme.bgr(color), np.float32)
        region = frame[y : y + 1, x0:x1].astype(np.float32)
        region *= 1.0 - alpha
        region += col[None, None, :] * alpha
        frame[y : y + 1, x0:x1] = region.astype(np.uint8)
