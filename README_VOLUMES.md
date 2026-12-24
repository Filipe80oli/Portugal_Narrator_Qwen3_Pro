# Volume das vozes — nivelamento (EBU R128)

Cada segmento gerado passa a ter a **mesma loudness**, seja qual for o motor, a
personagem ou o texto. Antes disto não havia nivelamento nenhum: o
`validate_audio()` só verifica RMS mínimo/máximo (qualidade), não o nível.

## O problema, medido

Numa cache real de âncoras do Qwen:

| Voz | Loudness | Pico |
|---|---:|---:|
| `narrator` | -17,6 LUFS | -2,8 dBFS |
| `audrey` | -19,3 LUFS | -4,8 dBFS |
| `clyde_littleton` | -22,9 LUFS | -5,8 dBFS |
| `tanner_hughes` | **-31,3 LUFS** | -14,3 dBFS |

Amplitude de **13,8 LU** entre a voz mais alta e a mais baixa — o ouvinte tem de
mexer no volume a cada troca de fala. É a queixa "algumas vozes estão a sair
baixas".

## O que é feito

[`tts/loudness.py`](tts/loudness.py), chamado em `AudiobookController._level_voice()`
para **todos** os segmentos que entram na exportação (novos e vindos da cache):

1. mede a loudness integrada do WAV (ITU-R BS.1770: filtro K, janelas de 400 ms
   com 75 % de sobreposição, gate absoluto de -70 LUFS e gate relativo de -10 LU
   — os mesmos parâmetros do `ebur128`/`loudnorm` do FFmpeg) e o pico com 4x de
   sobreamostragem;
2. aplica **um ganho constante** (`alvo - medido`) a toda a faixa, em float, e
   reescreve o ficheiro de forma atómica (ficheiro temporário + `os.replace`).

Não é um compressor: a dinâmica dentro da fala não é tocada (nada de
`dynaudnorm`/AGC, que bombearia a respiração da narração) e o número de amostras
não muda — a matriz temporal do modo Cinema e as durações já medidas continuam
válidas. A segunda passagem sobre o mesmo ficheiro não escreve nada.

Limites, todos derivados do próprio áudio:

| Limite | Valor | Porquê |
|---|---|---|
| Teto de pico (true peak) | `TTS_LOUDNESS_PEAK_DB = -1.5` dBFS | não clipar no PCM nem no overshoot do AAC |
| Corte máximo por passagem | `TTS_LOUDNESS_MAX_CUT_DB = 18` dB | um segmento alto desce, mas não desaparece |
| Tolerância | `TTS_LOUDNESS_TOLERANCE_DB = 0.1` dB | abaixo disto não se reescreve o ficheiro |

Se o pico não deixar chegar ao alvo (voz baixa com transientes altos), o
segmento fica o mais perto possível e isso fica dito no log, com o motivo:

```
🔊 Segmento 43: -31,3 → -18,7 LUFS (+12,6 dB) — pico em -14,1 dBFS (teto -1,5)
```

## O que NÃO faz

- **Não corrige chiado.** Um fundo de ruído audível é um problema de qualidade,
  não de volume: subir o segmento até ao alvo também subiria o chiado. O fundo é
  medido (percentil 10 do RMS em janelas de 50 ms) e, se ficar acima de
  `alvo - 30 dB` (com o alvo por omissão, -48 dBFS), o fim da geração escreve
  `⚠️ N segmento(s) com ruído de fundo audível … vale a pena regenerar`. A
  ferramenta lista-os com nomes. Tentou-se limitar o ganho por esse fundo e o
  resultado era pior: um segmento curto e sem pausas ("Sim.") não tem fundo para
  medir e o heurístico travava justamente as falas curtas.
- **Não nivela as âncoras automaticamente.** As âncoras alimentam a clonagem;
  quem quiser também pode nivelá-las: `tools/nivelar_volume.py --ancoras --aplicar`.
- **Não mexe nas pausas** (`pause_*.wav`) nem nas cópias com efeitos de voz
  (`seg_00042_fx_telephone_*.wav`), que são refeitas a partir do WAV base.

## Onde se ajusta

**⚙️ → Definições → Nivelar o volume das vozes (EBU R128)** + **alvo (LUFS)**,
nas duas GUIs (Tk e Qt), com passos de 0,5 LUFS. Chaves em
`config/user_settings.json`: `tts_loudness_enabled` (default `true`) e
`tts_loudness_target_lufs` (default `-18.0`).

Audiolivros/ACX vivem entre **-23 e -18 LUFS**; -18 mantém a voz (o sinal
principal do mix) com margem para música e efeitos por baixo. Desligar a opção
devolve o comportamento antigo (nível bruto do motor), sem apagar nada do que já
foi nivelado.

## Áudio já gerado

Nada precisa de ser regenerado: a nivelação atua sobre os WAVs existentes.

```bash
python tools/nivelar_volume.py                    # só mede a cache (leitura)
python tools/nivelar_volume.py --aplicar          # nivela os segmentos
python tools/nivelar_volume.py --aplicar --ancoras   # inclui âncoras/referências
python tools/nivelar_volume.py --alvo -20 --aplicar  # outro alvo
python tools/nivelar_volume.py --pasta D:/outro/cache
```

Exemplo de relatório (vozes reais, em cópia):

```
📏 Medição
   4 ficheiro(s) medidos
   Dispersão global: -31.3 a -17.6 LUFS (mediana -18.6; amplitude 13.8 LU)
   Face ao alvo de -18.0 LUFS: 2 baixo(s), 0 alto(s), 2 perto do alvo
   Ruído de fundo: -84.6 a -64.6 dBFS
   Por voz:
     tanner_hughes                    2 ficheiro(s)  mediana  -24.6 LUFS  (-31.3 a -17.9)  ⚠️
     narrator                         2 ficheiro(s)  mediana  -18.4 LUFS  (-19.2 a -17.6)

🔧 A nivelar
   [2/4] seg_00001.wav: -31.3 → -18.7 LUFS (+12.6 dB)

🔊 Nivelamento: 3/4 segmentos corrigidos | ganho -0.4 a +12.6 dB (2 a subir, 1 a descer; média 4.7 dB) | 1 já no alvo

✅ Verificação (medição depois da nivelação)
   Dispersão global: -18.7 a -18.0 LUFS (mediana -18.0; amplitude 0.7 LU)
   Por voz:
     tanner_hughes                    1 ficheiro(s)  mediana  -18.7 LUFS
     narrator                         2 ficheiro(s)  mediana  -18.0 LUFS
```

O `-18,7` (em vez de `-18,0`) é o teto de pico a atuar: aquela voz precisava de
+13,3 dB e o pico dela só dava +12,6 dB. Fica 0,7 LU abaixo das outras — dentro
do que o áudio permite.

## Interação com a cache

- A nivelação é feita **no próprio WAV de cache** (escrita atómica), por isso a
  exportação seguinte encontra o ganho abaixo da tolerância e não repete o
  trabalho. A cache antiga é corrigida na primeira exportação (ou com a
  ferramenta), sem reanalisar e sem regenerar áudio.
- O sidecar `.meta.json` não é tocado: o fingerprint é de texto+voz+velocidade,
  não do volume, e a nivelação não muda a duração.
- `pause_*` e as cópias `*_fx_*` são ignoradas; as cópias com efeito são
  reconstruídas a partir do WAV base (mais recente) na geração seguinte.
- **Custo**: medido num segmento real de 5,7 s, 17,5 ms para medir e 31 ms para
  medir e reescrever (~39 s e ~68 s, respetivamente, numa exportação de 2200
  segmentos) — uma vez por exportação, não por cada ficheiro gerado. O caso
  comum (já nivelado) só mede e não escreve.

## Verificação

```bash
python -m unittest discover -s test          # inclui test/test_loudness.py
```

`test/test_loudness.py` (39 testes) compara o medidor com o `ebur128` do FFmpeg
(±0,2 LU, e ±0,03 LU nos ficheiros reais medidos à mão), prova que níveis
diferentes convergem para a mesma loudness, que a duração/formato/canais são
preservados, que o pico respeita o teto, que é idempotente e que o fluxo de
geração nivela os segmentos novos e os que vêm da cache.

## Limitações conhecidas

- **Segmentos com menos de 400 ms** são medidos numa janela única (o ficheiro
  todo) em vez de janelas deslizantes: é uma aproximação, mas mantém as falas
  curtas ao nível das longas. O `ebur128` do FFmpeg devolve -70 LUFS nesses
  casos (nenhuma janela), pelo que não há referência externa para eles.
- **Sem scipy** (filtros IIR) a nivelação é simplesmente desligada — é uma
  melhoria de qualidade, nunca deve travar uma geração.
- **Corte limitado**: um segmento muito acima do alvo desce no máximo 18 dB por
  passagem e converge nas passagens seguintes (nunca passa do alvo).
- **O alvo não é atingido** quando o pico o impede; o ganho aplicado e o motivo
  ficam no log.
- **Pausas (`pause_ms`) e volumes de música/SFX** continuam em valores
  absolutos: não acompanham o alvo. Mudar o alvo de -18 para -23 baixa a voz,
  mas não a música nem os efeitos.
