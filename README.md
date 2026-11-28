# LIBRAS_CODE

Aplicacao para reconhecer datilologia de **Libras** (alfabeto A-Z) pela
webcam e mostrar a frase resultante em portugues na parte inferior da
janela. E a direcao Libras -> portugues; um avatar 2D (portugues -> Libras)
e trabalho futuro e nao faz parte do escopo atual.

## Instalacao

Instalacao global, sem venv (as dependencias e o comando `libras` ficam no
Python do sistema):

```
sudo python3 -m pip install --break-system-packages -r requirements.txt
sudo python3 -m pip install --break-system-packages -e .   #instala o comando `libras`
libras
```

Sem sudo, use `python3 -m pip install --user --break-system-packages` nos dois
comandos. O `--break-system-packages` e necessario no Arch por causa do PEP 668.
Modelos, tuning e dataset usam caminhos relativos: execute o app no diretorio
do projeto.

Modelos (MediaPipe hand landmarker) sao baixados automaticamente em `models/`
na primeira execucao. O `.task` e um zip: o app extrai os dois detectores
(`hand_detector.tflite` e `hand_landmarks_detector.tflite`), e os dois sao
necessarios.

## Uso

```
libras --camera 0              # webcam 0 (no diretorio do projeto)
python app.py --source video.mp4
python app.py --source video.mp4 --no-gui   # sem janela, so no terminal
```

Controles na janela de video:

| Tecla   | Acao                                     |
|---------|-------------------------------------------|
| Q/ESC   | sai                                      |
| Espaco  | confirma a letra atual                    |
| B       | apaga o ultimo caractere                  |
| C       | limpa a frase                             |
| ENTER   | salva a frase no historico                |
| H       | abre o historico                          |
| S       | fala a frase (tts local, ver abaixo)      |
| + / -   | sobe / desce o piso de confianca          |
| [ / ]   | encolhe / amplia a margem de votos        |
| T       | alterna o tema claro/escuro               |
| ?  /    | abre a lista de atalhos                   |

Os ajustes de `+ / - / [ / ]` ficam salvos em `models/tuning.json` e valem
nas proximas execucoes. Com `--log-misses data/misses.npz`, apagar com `B`
uma letra que acabou de entrar grava os landmarks dela no arquivo; depois

```
python tools/relabel_misses.py data/misses.npz --as <letra certa>
```

rotula os registros e anexa ao dataset de treino (`data/samples.npz`) --
o ciclo de melhora continua com `tools/train_classifier.py`. Para remover um
lote gravado com a pose errada antes de treinar:

```
python tools/prune_samples.py --dry-run --labels L --groups 1217-1276
python tools/prune_samples.py --labels L --groups 1217-1276   # grava com backup
```

M e W tem os tres dedos estendidos: em Libras M aponta para baixo e W para
cima, e e a orientacao que decide -- remover M por parecer W faz o M sumir.

Como e datilologia, uma letra precisa se **manter** na mesma pose por alguns
quadros (`--hold`, padrao 5) para entrar na frase, e depois de aceita ha um
`cooldown` para a mao poder sair e voltar. Uma pausa longa vira espaco entre
palavras.

## Sintese de voz (opcional)

Se `espeak-ng` (ou `espeak`) estiver instalado no sistema, a tecla `S`
fala a frase atual com voz em portugues, e `--tts` faz o app falar
automaticamente cada frase salva com ENTER -- uteis para o lado ouvinte
acompanhar sem olhar a tela:

```
sudo apt install espeak-ng          # Debian/Ubuntu
python app.py --tts
```

Sem espeak instalado o app continua funcionando: TTS e um extra, nao uma
dependencia.

## Modelos

O classificador estatico (`models/dactylology_clf.npz`) cobre as 20 letras
estaticas; e treinado com

```
python tools/train_classifier.py
```

Quando o dataset de L tem quadros de transicao (W/A) no lugar da pose correta,
use `--augment-l` e `--synthetic-l` para reforcar o L verdadeiro.

As 6 letras dinamicas (H, J, K, X, Y, Z) tem movimento e nao cabem num
quadro so. O modelo temporal (`models/dactylology_motion_clf.npz`) cobre
elas, e precisa de sequencias no dataset (cada rajada de gravacao do
`tools/collect_samples.py` vira um grupo). J e Z tem a mesma pose parada:
o que as separa e a forma do caminho da mao registrada no vetor temporal --
Z faz tres trechos com duas quinas, J um traco com gancho curvo e sem quina.

```
python tools/train_classifier.py --motion
```

O padrao e a coleta guiada, que vai girando as letras sozinhas: apos o
ENTER, o app mostra a letra grande, rode uma contagem e grave uma rajada
inteira (~1,2 s), repetindo ate voce digitar outra letra:

```
python tools/collect_samples.py --letras HJKXYZ --burst 36
```

Ao fim de cada rajada o app diagnostica a qualidade: se o deslocamento da
mao ficou quase nulo, ele avisa para repetir com mais movimento. Rajadas
muito curtas nao rendem janelas para o treino temporal -- o tamanho
minimo e `--min-janela` (padrao 4 quadros).

O detector de palma roda a cada `--palm-every` quadros (padrao 2) enquanto
uma mao esta seguida, e a cada quadro quando nao ha mao -- o landmarker
roda sempre.
