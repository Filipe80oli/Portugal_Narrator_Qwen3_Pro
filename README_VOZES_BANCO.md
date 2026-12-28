# Banco de vozes e catálogo PT-PT

As personagens não usam todas a mesma referência: cada uma recebe uma gravação
do banco em `voices/banco_de_vozes/`, escolhida pelo género e pela idade da
descrição. O banco é local (o `.gitignore` exclui `voices/`) e o índice é
construído por `tools/banco_vozes.py`.

## Vozes reais do FalAR-TTS (desativadas a 2026-12-23)

A 2026-12-22 o banco recebeu 18 gravações do corpus **FalAR-TTS**
(`--fonte falar`, CC BY 4.0) para substituir 18 vozes Gemini consideradas
problemáticas (F0 na fronteira da faixa ou género medido duvidoso, 3 delas
já desativadas). As gravações do FalAR-TTS são discurso parlamentar: na
audição de 2026-12-23 a entrega foi considerada estranha (fora de tom).
As 18 vozes `falar_*` ficaram **desativadas** (`utilizavel: false` no índice,
com o motivo) e as 15 Gemini que elas substituíram continuam desativadas
(eram as vozes problemáticas). O banco fica com as restantes vozes Gemini
Studio e as 2 gravações do utilizador. Os WAVs das `falar_*` continuam em
disco, para consulta ou rollback.

## Vozes de anúncio/atendimento desativadas (2026-12-23)

As transcrições mostraram que algumas gravações do catálogo Gemini Studio são
anúncios ou atendimento telefónico (marcas, números de telefone, gravações
fora do horário), não narração. Seis foram desativadas com motivo no índice:
`pt_pt_mulheres_adultas_01_maria_da_graca`,
`pt_pt_mulheres_adultas_03_teresa_barreto`,
`pt_pt_mulheres_adultas_04_paula_sobral`,
`pt_pt_mulheres_adultas_09_claudia_ramos`,
`pt_pt_homens_adultos_05_carlos_magno` e
`pt_pt_homens_adultos_16_alexandre_herculano_reis`. O banco fica com 119
vozes ativas (161 no total). Outras gravações de anúncio menos evidentes
continuam ativas: ouvir com `--ouvir <id>` antes de gerar.

## Transcrição das vozes para clonagem ICL

As vozes do catálogo Gemini Studio e as gravações do utilizador não têm
transcrição (`texto_catalogo` é a frase pedida ao Gemini, não o que o WAV
diz). Sem `texto`, o Qwen clona só pelo timbre (x-vector) e, medido neste
projeto, 1 em cada 6 segmentos sai com outro falante; mesmo quando não troca,
o F0 chegou a variar 3,3 semitons entre execuções — o narrador parece mudar
de voz.

A 2026-12-23 o campo `texto` das vozes Gemini e das gravações do utilizador
foi preenchido com a transcrição automática do próprio WAV
(`faster-whisper`, modelo `large-v3`; campo `texto_origem =
"asr:faster-whisper-large-v3"`). Com `texto`, o motor clona em modo **ICL**
(texto alinhado com o áudio), mais estável: no ensaio com o narrador
(8 gerações em cada modo) o desvio médio de F0 foi 0,8 st em ICL contra
1,5 st em x-vector; o pior caso passou de 3,3 st para 2,9 st. A 2026-12-23,
no ensaio com parágrafos do Madame Bovary, o clone passou a usar
temperatura 0,05: com 0,15, 2 de 8 parágrafos passaram de 2 st (3,05 e
3,73 st); com 0,05, 15 de 16 parágrafos ficaram ≤ 2,04 st (média 1,20 st),
com uma nota de rodapé a 4,83 st. A transcrição é de máquina: pode
trocar um nome ou um número — corrige-se à mão no `indice.json` se a voz
sair com uma palavra errada. A reindexação (`--indexar` e o arranque)
**preserva** o `texto` enquanto o WAV não mudar; um WAV substituído perde a
transcrição antiga e precisa de uma nova (`--transcrever` na importação).
A voz sem transcrição que cubra o áudio continua a ser clonada só pelo
timbre.

### Corte local da voz do Rodrigo (2026-12-25)

O WAV e o `texto` da voz `pt_pt_crianca_menino_05_rodrigo` foram encurtados
para 2 frases (5,60 s, 16 palavras), só nesta máquina, em
`voices/banco_de_vozes/`. Esta pasta e `_backups/` estão fora do Git: noutra
máquina o corte não vem com o repositório e tem de ser reposto a partir do
catálogo original. A reindexação normal preserva o corte; um índice refeito
de raiz perde o `texto` curto (a voz passa a clonar só pelo timbre) e uma
reimportação com `--refazer` repõe o WAV original. Os originais (14,0 s, 51
palavras) estão em `_backups/rodrigo_wav_curto_20261225/` e
`_backups/rodrigo_texto_curto_20261225/`.

## Usar o catálogo como banco (sem cópias)

O banco atual é o próprio catálogo do Gemini Studio: `voices/banco_de_vozes/`
tem as pastas `01_criancas_meninas/`, `02_criancas_meninos/`, … e um
`indice.json` escrito no lugar, com o `wav` de cada voz relativo a essa pasta.
Para o reconstruir depois de acrescentar vozes:

```bash
python tools/banco_vozes.py --indexar
```

- não copia nem normaliza nada: as 143 gravações ficam onde estão;
- mede F0 e duração de cada uma (a escolha usa a F0 para separar vozes que
  contracenam) — mas só na primeira vez ou quando o áudio muda: o índice
  guarda uma impressão digital BLAKE2b do conteúdo de cada ficheiro e
  reaproveita as métricas das vozes que ficaram iguais. A impressão digital
  apanha uma gravação substituída mesmo que o novo ficheiro tenha o mesmo
  tamanho e a data de modificação preservada;
- a subpasta `narrador/` entra na categoria de narração. Versões do mesmo
  áudio em resoluções diferentes (o original 44/48 kHz ao lado da cópia
  24 kHz mono) contam como UMA voz: fica a de 24 kHz mono;
- a categoria continua a sair da **idade** e do género do catálogo;
- se o catálogo mudar depois da indexação, o **arranque refaz o índice
  sozinho**, em segundo plano. Como a indexação é incremental, no banco de
  143 vozes a reindexação demorou ~0,25 s e a verificação por impressão
  digital ~0,15 s; a medição completa inicial é que leva ~80 s. O registo diz
  quantas vozes entraram e o comando manual continua a funcionar. Nas
  **Definições** → «Reindexar o banco de vozes no arranque» pode desligar-se:
  nesse caso o arranque só avisa e mostra o comando. A reindexação automática
  só se aplica a este catálogo no lugar; um banco importado (`--catalogo`)
  escreve o índice no próprio importador;
- `voices/banco/` (o banco importado antigo) deixa de ser usado: pode ficar
  no disco, mas a app já não o lê.

Uma análise antiga guarda ids do banco anterior. **Ao abrir**, a app reatribui
as vozes que já não existem no catálogo atual — incluindo escolhas manuais
órfãs, que ficam fixas na voz nova —, limpa a âncora antiga (o painel mostra
«por preparar»), grava a análise com backup `.json.bak` e mostra no registo um
pequeno relatório das trocas. As âncoras novas são copiadas no próximo
**▶/GERAR** (ou em **🎲 Vozes automáticas**). Uma análise cujos ids todos
existam no banco não é reescrita.

## Importar o catálogo criado no Gemini Studio

O catálogo é uma pasta com `01_criancas_meninas/`, `02_criancas_meninos/`, …,
cada uma com um `perfil_vozes.json` e os respetivos WAV. Também pode haver um
`voice_catalog.json` com a lista completa.

```bash
python tools/banco_vozes.py --catalogo ~/Downloads/catalogo
```

Este modo **copia** as gravações para dentro do banco (`categoria/`); usa-o
para um catálogo externo, não para `voices/banco_de_vozes`, onde o `--indexar`
indexa no lugar. O importador:

- normaliza cada amostra para mono 24 kHz e mede duração/F0;
- guarda a frase do catálogo em `texto_catalogo` (metadado) e **não** em
  `texto`: a `sampleSentence` é a frase pedida ao Gemini, não a transcrição
  do WAV que ficou em disco. Com `--transcrever`, a transcrição é feita a
  partir do áudio importado e só então guardada em `texto` (clonagem ICL);
  sem ela, a voz é clonada pelo timbre (x-vector), que é o modo seguro;
- decide a categoria pela **idade**, não pela pasta: uma "mulher jovem" de 29
  anos entra em `adulto_f` (25-59), que é a categoria que as personagens dessa
  idade procuram;
- guarda nome, sotaque, timbre, papel sugerido, `ttsVoiceRef` e `ttsPrompt` no
  índice, para aparecerem no seletor;
- não apaga as vozes que já existiam: acrescenta. `--refazer` substitui as
  entradas com o mesmo id.

Para um `voice_catalog.json` guardado fora das gravações:

```bash
python tools/banco_vozes.py --catalogo ~/Downloads/voice_catalog.json \
    --catalogo-pasta voices/banco_de_vozes
```

No exemplo do catálogo, o narrador é o **António Valente**. Para o ter também
na categoria própria de narração (e não só entre os homens adultos):

```bash
python tools/banco_vozes.py --narrador pt_pt_homens_adultos_01_antonio_valente
```

## Como o elenco recebe voz

`tts/voice_bank.py` atribui o elenco inteiro de uma vez
(`atribuir_elenco`), antes de as âncoras serem copiadas:

1. a categoria sai do género e da idade (descrição, campo `gender`, nome);
2. dentro da categoria, prefere a voz de idade mais próxima — com 30 vozes
   adultas, uma personagem de 58 anos não fica com a voz de 31;
3. o desempate é estável (hash de personagem + voz), pelo que a mesma
   personagem soa igual entre execuções e o cache do áudio continua a bater;
4. não repete vozes no mesmo elenco enquanto houver alternativas;
5. as personagens que contracenam no mesmo trecho são atribuídas primeiro e
   com uma separação mínima de F0 (`F0_SEPARACAO_MIN_HZ`, 25 Hz) **dentro do
   mesmo género e da mesma categoria**. A separação não troca um adulto por
   um adolescente só para cumprir o limiar: se não houver voz separada na
   categoria, escolhe a que mais se afasta. Num livro com 50 personagens não
   há espaço para todos a 25 Hz; o grupo do trecho (por exemplo, os cinco de
   uma cena) é que é separado, e o resto reparte as vozes que sobram;
6. um WAV escolhido à mão nunca é substituído pelo banco;
7. uma voz cujo F0 medido está fora da faixa da sua categoria **não é
   oferecida** (`voice_bank.f0_plausivel`). O catálogo é feito por pastas e tem
erros: no banco atual, 41 de 143 gravações estão na faixa errada — a pasta das
«mulheres idosas» mede 112-126 Hz (são vozes de homem) e boa parte das
«mulheres adultas» fica nos 135-160 Hz. Oferecê-las punha uma mulher do elenco
a soar a homem, apesar de a categoria dizer o contrário. Se a categoria inteira
estiver fora da faixa, a escolha desce um degrau de idade (uma idosa fica com
voz de adulta — género certo, idade aproximada) em vez de usar a voz errada; e
se nenhuma categoria da cadeia tiver voz plausível, volta-se à primeira: uma
voz do banco (PT-PT real) é melhor do que nenhuma. Uma voz sem F0 medido
continua a ser aceite.

### Âncoras fora do género e da idade

As âncoras geradas por descrição (`VoiceDesign`) não obedeciam ao género nem à
idade: no «Contando Milagres», duas personagens masculinas com a MESMA
descrição («Voz neutra, tom neutro») saíram a 85 Hz e a 217 Hz — a de 217 Hz
soa a mulher/criança. Agora cada âncora gerada é medida e comparada com a faixa
do género e da idade (`tts/f0_calibration.py`):

| Categoria | Faixa de F0 aceite |
|---|---|
| homem adulto | 85-155 Hz |
| mulher adulta | 165-255 Hz |
| homem jovem | 95-185 Hz |
| mulher jovem | 175-275 Hz |
| idoso / idosa | 85-165 / 150-245 Hz |
| criança | 200-420 Hz |

- Uma tentativa fora da faixa é rejeitada e repetida (cada tentativa muda a
temperatura); o registo diz quantos Hz saíram e o que era esperado.
- Se as quatro tentativas falharem, fica a mais próxima da faixa, corrigida até
**6 semitons** — nunca se fica sem âncora, porque sem ela a personagem muda de
voz a cada segmento.
- Género desconhecido não tem faixa: não se rejeita às cegas.
- As vozes do banco e os WAV escolhidos pelo utilizador não passam por esta
  verificação: no banco a voz já é escolhida por categoria (ver o ponto 7), e a
  escolha manual manda.

O botão **«Regerar âncoras»** passa a olhar também para a faixa: uma âncora cuja
voz medida está fora do género/idade entra na lista (com o motivo no registo) e
é refeita, tal como as que têm a descrição desatualizada.

A atribuição separa as vozes de **referência**, mas o Qwen3-TTS comprime o
F0 na saída: no ensaio do capítulo, as referências de 149 Hz e 206 Hz saíram
ambas a ~181 Hz. Por isso a geração faz uma última passagem
(`tts/f0_calibration.py`, antes de criar o M4B): mede o F0 mediano de cada
personagem no áudio já gerado e aplica **um** deslocamento de pitch por
personagem, para o aproximar do F0 da voz atribuída. A entoação dentro da
personagem é preservada (o deslocamento é o mesmo em todas as falas) e a
duração não muda (`asetrate` + `atempo`). As versões corrigidas ficam em
`*_f0.wav`; o cache dos segmentos não é alterado.

O deslocamento efetivo de cada personagem fica guardado no `.analysis.json`
(`characters[cid].f0_calibracao`). O ▶ do painel reutiliza exatamente esse
deslocamento (`calibrar_preview` → `aplicar_semitons`), em vez de medir outra
vez a amostra: assim o painel toca o mesmo desvio que o M4B, mesmo que o texto
da amostra tenha outro F0. Um desvio de zero também é guardado — se o M4B não
foi deslocado, o ▶ também não inventa uma correção.

A calibração guardada só é usada enquanto a voz for a mesma: a assinatura
inclui o motor, o modo, a voz do banco, o texto de clonagem e o **hash** da
referência. Mover o WAV para `voices/` não a invalida; escolher outra
referência, mudar de motor ou de voz do banco invalida, e o ▶ volta a medir a
amostra para o F0 da voz atribuída. Em «design» não há voz de referência e
nenhum dos dois caminhos é calibrado.

A voz entra na chave do cache (`_segment_voice_key`): mudar de voz no painel
obriga a gerar de novo os segmentos dessa personagem.

## Alterações manuais no painel

- **🎚️ por personagem** abre o banco com pesquisa por nome/sotaque/timbre/papel
  e filtro por categoria. «▶ Ouvir» toca a gravação; «Usar esta voz» fixa-a em
  `bank_voice` + `bank_voice_manual`. A escolha manual vale mesmo que a
  categoria da voz não seja a da personagem.
- **↺ Automática** (no mesmo diálogo) limpa a escolha manual e devolve a
  personagem ao algoritmo.
- **🎙️ .wav** continua a ser a voz do utilizador: limpa a voz do banco e nunca
  é substituída.
- **🎨 design / 🎙️ clone** escolhe, por personagem, se a voz é gerada da
  descrição (VoiceDesign) ou clonada da referência. Em `design` com uma voz
  escolhida à mão, o VoiceDesign usa o `ttsPrompt` dessa voz como descrição; sem
  escolha manual, a voz do banco fica guardada mas não é usada.
- **🎲 Vozes automáticas** (barra do elenco) reatribui as vozes às personagens
  sem escolha manual nem WAV próprio. É o que faz uma análise antiga passar a
  usar o catálogo novo; as escolhas manuais ficam intactas. Uma referência em
  falta (cache limpo, caminho antigo) é limpa e deixa de bloquear a atribuição;
  um WAV do utilizador que ainda exista nunca é substituído.
- **📋 Folha de elenco** exporta um CSV (personagem, voz, idade, sotaque, modo,
  clonagem ICL/timbre, origem e estado) para rever antes de gerar. É só
  leitura: não altera a análise nem as vozes escolhidas.

A voz escolhida aparece na coluna **REFERÊNCIA** (`🎙️ Matilde`) e o estado no
chip do painel. Numa escolha manual, o áudio é copiado para a âncora no próximo
**▶** ou **GERAR**. Em **🎲 Vozes automáticas**, a cópia é feita logo em segundo
plano; até estar pronta, o estado é «voz do banco (por preparar)», não um erro.
As cópias correm em paralelo (4 de cada vez por omissão,
`BANK_ANCHOR_WORKERS` em `config/settings.py`), pelo que um elenco grande fica
pronto mais depressa sem abrir uma thread por personagem. O VoiceDesign não é
carregado nesta preparação: só entra depois, uma personagem de cada vez, para
quem ficou sem voz do banco.

## Verificar o banco com o ICL (`tools/verificar_icl_banco.py`)

`tools/verificar_icl_banco.py` gera 2 segmentos individuais e 4 em lote com o
`ref_text` real de uma voz do banco e mede três coisas: se o áudio é válido
(F0 e duração), a transcrição automática (`faster-whisper`, modelo `small`) e
a semelhança do falante. O resultado fica em `tools/icl_banco_resultado.json`
(último resultado, histórico e resumo de várias vozes). Fica só local e é
ignorado pelo Git: contém excertos do livro e caminhos locais.

```bash
python tools/verificar_icl_banco.py                 # voz escolhida pelo banco
python tools/verificar_icl_banco.py --voz-id <id> --sem-xvector
python tools/verificar_icl_banco.py --varias-vozes todas \
    --varias-categorias adulto_m,adulto_f,crianca_m,crianca_f \
    --varias-por-categoria 2 --sem-xvector
```

### `--varias-vozes`

Corre o mesmo teste, uma voz de cada vez, com o modelo carregado e os vetores
do falante calculados uma só vez. Aceita `todas` (com `--varias-categorias` e
`--varias-por-categoria N`, que escolhe N vozes por categoria, espaçadas pela
ordem de F0) ou uma lista de IDs separada por vírgulas. No modo `todas`, as
vozes sem `texto` ficam de fora; um ID pedido sem `texto` dá erro. Cada voz
entra no histórico do JSON e o resumo comparativo fica em `varias_vozes`; o
código de saída é 0 só se todas passarem.

### Regra da ASR da referência curta

O WAV de referência é transcrito e comparado com o `texto` do banco (WER e
CER). Com 25 ou mais palavras, a referência passa só se `WER <= 0.35`. Com
menos de 25 palavras também passa se `CER <= 0.20`: em referências curtas o
ASR pode dividir ou juntar palavras e o WER sobe, mas o CER mostra que o texto
confere. Os limites ficam em `meta.asr.limiares` (`wer_max`,
`ref_palavras_curta`, `ref_cer_max`).

### `--so-referencia`

Verifica só a ASR da referência de todas as vozes ativas do banco, em CPU e
sem geração: transcreve o WAV de cada voz, aplica a regra da referência e
lista as que falham. Devolve o código de saída 1 se alguma falhar (0 se todas
passarem). Não altera o banco nem escreve o JSON do teste.

### Critério do falante

Cada segmento gerado é comparado com as vozes do banco pelo vetor do próprio
Qwen (`ref_spk_embedding`, cosseno centrado na média das vozes). O bloco passa
se a **mediana do ICL** dos 6 segmentos (2 individuais + 4 do lote) for
**>= 0.50** (`FALANTE_MEDIANA_MIN`). A posição da voz pedida (1 = a mais
parecida) e a margem por segmento ficam como aviso (`avisos_falante`), sem
fazer falhar. A comparação x-vector não conta para o código de saída, salvo
com `--exigir-xvector`; com `--sem-falante` esta parte não corre.

## Licenças

As vozes do Gemini Studio são sintéticas, criadas pelo utilizador. O áudio
gerado por um serviço externo pode ter condições de uso próprias: confirma nos
termos do Gemini se o uso comercial do áudio é permitido. As vozes dos corpora
públicos (FalAR-TTS, CAMÕES SI) e as gravações locais mantêm a licença indicada
no `LEIA-ME.md` que as acompanha.
