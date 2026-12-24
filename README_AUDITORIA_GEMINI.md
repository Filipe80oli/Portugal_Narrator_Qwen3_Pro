# Auditoria da análise com IA (Gemini, Cloudflare Workers AI, OpenRouter)

A auditoria revê a atribuição de vozes de uma análise guardada
(`.analysis.json`) e propõe correções para falas mal atribuídas. O objetivo é
a narração ficar consistente: cada personagem mantém a mesma voz do princípio
ao fim do livro.

Há três motores de IA (mais o método antigo):

| Motor | Modelo | Como decide | Onde entra |
|---|---|---|---|
| **Gemini** (principal) | `gemini-3.5-flash-lite` (+ alternativos) | Vê a cena à volta, o elenco e o checklist de 10 critérios | `core/gemini_audit.py` |
| **Cloudflare Workers AI** (alternativo) | `@cf/zai-org/glm-4.7-flash` | O mesmo prompt, checklist, janela de cena e validação | `core/cloud_audit.py` |
| **OpenRouter** (alternativo) | `z-ai/glm-5.3:free` | O mesmo prompt, checklist, janela de cena e validação | `core/cloud_audit.py` |
| **Ollama** (método antigo) | modelo local | Vê cada fala sozinha (até 800 caracteres) | `core/analysis_reviser.py` |

O checklist das definições decide se é usada a auditoria com IA ou o Ollama.
Dentro da auditoria com IA, o campo **Motor da auditoria** escolhe a ordem dos
motores. O Gemini continua a ser o principal.

## Usar ou não a auditoria com IA (checklist)

Em **Definições → Auditoria da análise com Gemini**:

- **Usar API Gemini para auditar e corrigir vozes (em vez do Ollama)** —
  ligado, os botões «🔎 Auditar análise» e «🛠️ Corrigir falas» usam a
  auditoria com IA (motor escolhido abaixo); desligado, fica o método antigo
  (Ollama). Por omissão está desligado.
- **Auditar todas as falas (não só as que estão no narrador)** — ligado,
  revê também falas já atribuídas a outra personagem. Desligado, só as falas
  que ficaram no narrador.
- **Chave da API Gemini** — campo próprio (fica em
  `config/user_settings.json`). Também pode vir da variável de ambiente
  `GEMINI_API_KEY` (ou `GOOGLE_API_KEY`).
- **Modelo Gemini** — por omissão `gemini-3.5-flash-lite`. Se o modelo pedido
  estiver sobrecarregado ou tiver sido retirado (HTTP 503, 404 ou 5xx), o
  cliente tenta por ordem `gemini-3.5-flash-lite`, `gemini-3.8-flash`,
  `gemini-3.5-flash` e `gemini-flash-latest`. O relatório mostra o modelo
  que respondeu e esse modelo fica a ser usado nos lotes seguintes (não
  repete o 503/404 em cada lote).
- **Motor da auditoria** — `Automático` (por omissão), `Só Gemini`,
  `Cloudflare Workers AI (GLM-4.7-Flash)` ou `OpenRouter (GLM-5.3:free)`.
  - `Automático`: Gemini → Cloudflare → OpenRouter. Em cada lote, se um motor
    falhar, o pedido passa ao seguinte que tiver chave; o motor que respondeu
    fica a ser o primeiro nos lotes seguintes.
  - `Só Gemini`: só a API Gemini (comportamento anterior).
  - `Cloudflare Workers AI`: Cloudflare e, se falhar, OpenRouter.
  - `OpenRouter`: só o OpenRouter.
- **Cloudflare Account ID** e **Cloudflare API token** — para o Workers AI.
  Também podem vir das variáveis `CLOUDFLARE_ACCOUNT_ID` e
  `CLOUDFLARE_API_TOKEN`. O token precisa da permissão **Workers AI: Read**
  (o template «Workers AI» do painel Cloudflare já a dá).
- **Chave da API OpenRouter** — campo próprio, ou a variável
  `OPENROUTER_API_KEY` no ambiente.

Ao preencher a primeira chave (Gemini, Cloudflare ou OpenRouter), o checklist
liga-se automaticamente; quem quiser o Ollama desliga-o depois. Se já houver
uma chave (guardada ou no ambiente) mas o checklist estiver desligado, o log
avisa como ativar a auditoria com IA.

## Chaves e limites gratuitos

- **Gemini**: a chave cria-se em <https://aistudio.google.com/apikey>. A
  chave não é mostrada no log nem enviada no URL (vai no header
  `x-goog-api-key`).
- **Cloudflare Workers AI**: o `account_id` está no painel Cloudflare; o token
  cria-se em *My Profile → API Tokens → Create Token*. O plano gratuito dá
  10.000 neurons/dia (sem cartão) — cerca de 6 auditorias de 300 falas por
  dia. O endpoint é
  `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/@cf/zai-org/glm-4.7-flash`.
  O raciocínio do GLM-4.7-Flash é desligado (`enable_thinking: false`) para a
  resposta JSON ser mais rápida e gastar menos tokens.
- **OpenRouter**: a chave cria-se em <https://openrouter.ai/keys>. O modelo
  `z-ai/glm-5.3:free` tem 20 pedidos/min e 50/dia sem créditos (cerca de uma
  auditoria de 300 falas por dia, porque cada passagem faz ~36 lotes).
- As chaves vão no header `Authorization: Bearer` (nunca no URL) e ficam em
  texto simples no `config/user_settings.json` local.

## Ritmo dos pedidos (pausa e nova tentativa)

Os planos gratuitos têm limite por minuto; 36 lotes seguidos davam HTTP 503
no Gemini. Por isso:

- há uma pausa de `GEMINI_LOTE_PAUSA` (2 s) entre lotes;
- um lote com 429/5xx ou erro de rede/timeout é repetido até
  `GEMINI_LOTE_TENTATIVAS` (3) vezes, com espera crescente
  (`GEMINI_LOTE_ESPERA` = 4 s, 8 s);
- a pausa e as esperas só acontecem nas chamadas reais (os testes não
  dormem); erros permanentes (chave inválida, resposta vazia, 404) não são
  repetidos.

As constantes estão em `config/settings.py`.

## O que acontece

1. **🔎 Auditar análise** — mostra o relatório de regras de sempre. Com o
   checklist ligado, acrescenta uma secção **AUDITORIA GEMINI** (ou
   **AUDITORIA CLOUDFLARE** / **AUDITORIA OPENROUTER** / **AUDITORIA IA**
   quando é usado o modo automático) com as correções propostas (de → para,
   confiança e motivo). Não grava nada.
2. **🛠️ Corrigir falas** — com o checklist ligado, corre a mesma auditoria,
   mostra a pré-visualização e pede confirmação. Só grava depois de
   confirmares; a versão anterior fica em `.json.bak`. As vozes concretas não
   mudam: só o `character_id` dos segmentos.

O âmbito é uma amostra uniforme até 300 falas por passagem (o mesmo limite do
revisor antigo). Se ficarem falas por rever, corre outra vez.

## Checklist de auditoria (critérios do prompt)

1. **Tag nominal** — quem introduz ou conclui a fala («disse X», «X respondeu»)
   é o falante.
2. **Ordem da conversa** — numa troca sem tags, a fala pertence a quem
   responde; as réplicas alternam entre os presentes.
3. **Voz narrativa** — narração, pensamentos e tags puras ficam no narrador.
4. **Interlocutor não é falante** — um nome dentro da fala («John, vem cá») é
   quem ouve, não quem fala.
5. **Discurso indireto não é tag** — «Ele disse que…» não atribui a fala a Ele.
6. **Género e idade** — «disse ela/ele», «o rapaz», «a mulher» têm de
   concordar com a personagem.
7. **Evidência à volta** — usa os segmentos anteriores e seguintes.
8. **Só o elenco** — nunca inventa personagens.
9. **Consistência** — o mesmo falante para falas equivalentes na mesma cena.
10. **Dúvida** — sem evidência, não propõe alteração.

Estes 10 critérios, a janela de cena (segmentos anteriores e seguintes), o
formato de resposta (JSON `schema` estrito) e a validação são os mesmos nos
três motores: o Cloudflare e o OpenRouter usam o mesmo `build_audit_prompt` e
o mesmo `RESPONSE_SCHEMA` do Gemini, através de `core/cloud_audit.py`.

As propostas com confiança `baixa` são ignoradas, bem como nomes que não
existem no elenco. Para mudar uma fala para `narrator` (só no âmbito «todas
as falas»), a confiança tem de ser `alta` e o motivo tem de citar a pista
(tag pura, narração ou pensamento).

## Linha de comandos

```bash
# Relatório de regras + propostas Gemini (motor das definições ou forçado)
python tools/auditar_analise.py --motor gemini
python tools/auditar_analise.py analyses/livro.analysis.json --motor gemini --todas

# Motores alternativos (o mesmo checklist e janela de cena)
python tools/auditar_analise.py --motor cloudflare
python tools/auditar_analise.py --motor openrouter

# Aplicar as propostas (confirmação; --sem-confirmar para scripts)
python tools/auditar_analise.py --corrigir --motor gemini
python tools/auditar_analise.py --corrigir --motor gemini --todas --sem-confirmar
python tools/auditar_analise.py --corrigir --motor cloudflare --todas

# Método antigo (Ollama), como antes
python tools/auditar_analise.py --corrigir --motor ollama
```

Sem `--motor`, o CLI segue o checklist das definições (`auto`): ligado usa a
auditoria com IA e o `motor_auditoria` das definições; desligado usa o Ollama.
Se a auditoria com IA estiver ligada mas faltar a chave, a auditoria de regras
continua e o aviso aparece no fim.

## Ficheiros

| Ficheiro | Papel |
|---|---|
| `core/gemini_audit.py` | Cliente REST Gemini, checklist, prompt, validação, pausa/retry e relatório |
| `core/cloud_audit.py` | Clientes Cloudflare Workers AI e OpenRouter, escolha/fallback de motor e `audit_with_ai` |
| `core/analysis_reviser.py` | Método antigo (Ollama); não foi alterado |
| `ui/app.py` | Controlador: botões «Auditar análise» e «Corrigir falas» |
| `ui/settings_window.py`, `ui/qt_settings.py` | Checklist, motor e campos Gemini/Cloudflare/OpenRouter |
| `tools/auditar_analise.py` | `--motor`, `--todas`, `--so-narrador`, `--gemini-modelo` |
| `test/test_gemini_audit.py` | Testes sem rede (cliente Gemini, validação, pausa/retry, CLI e GUI) |
| `test/test_cloud_audit.py` | Testes sem rede (clientes Cloudflare/OpenRouter, fallback e `audit_with_ai`) |

## Limitações

- Só é enviado para a API o texto das falas e dos segmentos vizinhos (até 600
  caracteres por segmento), mais nomes/descrições do elenco. O livro completo
  não é enviado. Isto é igual nos três motores.
- A API Gemini é um serviço externo pago/acima do limite gratuito: cada
  passagem faz cerca de `falas / 8` pedidos. O Cloudflare e o OpenRouter têm
  limites diários gratuitos (ver acima).
- O motor não é perfeito: as propostas devem ser confirmadas na
  pré-visualização. Não foi medido o ganho de acurácia face ao Ollama neste
  projeto (o conjunto de ouro existe em `evaluation/attribution_gold/`).
- A API pode mudar de modelo; se o modelo por omissão deixar de existir, o
  erro da API aparece no log e o campo «Modelo Gemini» permite trocar. O
  modelo Cloudflare/OpenRouter é fixo em `core/cloud_audit.py`
  (`CLOUDFLARE_MODEL_DEFAULT`, `OPENROUTER_MODEL_DEFAULT` em
  `config/settings.py`).
- O prompt usa o endpoint `generateContent` (`v1beta`), que a Google mantém
  suportado embora recomende a Interactions API para projetos novos.
- Os clientes Cloudflare e OpenRouter foram testados sem rede (pedidos e
  respostas simulados); ainda não houve uma chamada real com chave.
