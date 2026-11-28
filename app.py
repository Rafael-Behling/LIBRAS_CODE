"""Ponto de entrada: o app vive no pacote (`libras.app`), este arquivo so
mantem `python app.py` funcionando de dentro do repositorio.

Uso:
    python app.py                # webcam 0
    python app.py --source video.mp4 --no-gui

Ou, com o pacote instalado no sistema (sem venv):
    sudo python3 -m pip install --break-system-packages -e .
    libras                       # mesmo app, via [project.scripts]
"""

from libras.app import main

if __name__ == "__main__":
    raise SystemExit(main())
