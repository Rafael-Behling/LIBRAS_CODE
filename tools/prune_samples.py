"""Remove amostras poluidas de data/samples.npz.

Por que existe: o coletor anexa tudo e um lote gravado com a pose errada (ou
rotulado errado com relabel_misses) ensina o modelo errado para sempre. O
caso que motivou a ferramenta: 51 das 69 amostras de "L" tinham o indicador
dobrado -- parecem um G relaxado, e era isso que fazia o G ao vivo sair como
L. Cuidado com "M" e "W": as duas tem indicador/medio/anelar estendidos; em
Libras o M aponta os dedos para baixo e o W para cima, entao a orientacao
decide. Remover o lote de M por parecer W foi o que fez o M sumir do app.

Uso:
    python tools/prune_samples.py --labels M                # a letra inteira
    python tools/prune_samples.py --groups 1217-1276        # rajadas na faixa
    python tools/prune_samples.py --labels T --groups 30-40 # os dois, junto
    python tools/prune_samples.py --dry-run ...             # so mostra

Sem nenhum filtro o programa nao faz nada e avisa. Antes de sobrescrever o
arquivo original grava um backup com timestamp na mesma pasta.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np


def parse_ranges(spec: str) -> list:
    """'10-20,30' -> [(10, 20), (30, 30)]; erro em faixa invertida."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            a, b = int(a), int(b)
            if a > b:
                raise ValueError(f"faixa invertida: {part}")
            out.append((a, b))
        else:
            out.append((int(part), int(part)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", default="data/samples.npz")
    ap.add_argument("--out", default=None, help="padrao: sobrescreve --samples (com backup)")
    ap.add_argument("--labels", default="", help="letras a remover, sem espaco (ex.: ML)")
    ap.add_argument("--groups", default="", help="faixas de rajada a remover (ex.: 1217-1276,1300)")
    ap.add_argument("--dry-run", action="store_true", help="so mostra o que removeria")
    args = ap.parse_args(argv)

    src = Path(args.samples)
    if not src.exists():
        print(f"dataset nao encontrado: {src}", file=sys.stderr)
        return 1

    letras = {c for c in args.labels.upper() if c.isalpha()}
    faixas = parse_ranges(args.groups) if args.groups else []
    if not letras and not faixas:
        print("nada a remover: passe --labels ou --groups", file=sys.stderr)
        return 1

    d = np.load(src, allow_pickle=False)
    n = len(d["labels"])
    labels = np.array([str(x) for x in d["labels"]])

    remove = np.zeros(n, bool)
    if letras:
        remove |= np.isin(labels, sorted(letras))
    if faixas:
        if "groups" not in d:
            print("dataset sem 'groups': nao da para remover por faixa de rajada", file=sys.stderr)
            return 1
        groups = d["groups"].astype(np.int64)
        for a, b in faixas:
            remove |= (groups >= a) & (groups <= b)

    n_out = int(remove.sum())
    if n_out == 0:
        print("nenhuma amostra casou com os filtros; nada a fazer")
        return 0

    antes = {c: int((labels == c).sum()) for c in sorted(set(labels))}
    print(f"removendo {n_out} de {n} amostras")
    for c in sorted(set(labels[remove])):
        print(f"  {c}: -{int((labels[remove] == c).sum())} (de {antes[c]})")

    if args.dry_run:
        print("dry-run: nada foi gravado")
        return 0

    out = Path(args.out) if args.out else src
    if out == src:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = src.with_name(f"{src.stem}.backup-{stamp}{src.suffix}")
        shutil.copy2(src, backup)
        print(f"backup: {backup}")

    # so as colunas com uma linha por amostra sao filtradas; o resto passa
    mantidos = np.flatnonzero(~remove)
    dados = {}
    for k in d.files:
        arr = d[k]
        dados[k] = arr[mantidos] if arr.shape[:1] == (n,) else arr
    np.savez_compressed(out, **dados)

    depois = {c: int((dados["labels"] == c).sum()) for c in sorted(set(map(str, dados["labels"])))}
    print(f"gravado em {out}: {len(dados['labels'])} amostras")
    print("antes  :", " ".join(f"{c}:{v}" for c, v in antes.items()))
    print("depois :", " ".join(f"{c}:{v}" for c, v in depois.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
