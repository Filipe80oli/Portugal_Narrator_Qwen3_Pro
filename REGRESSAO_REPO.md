# Regressão do repositório — 25/10/2026

## O que aconteceu

O repositório estava no branch **`test`** quando a revisão foi feita. Por volta das
**14:05** foi feito um checkout para **`main`**:

```
b64b4df HEAD@{0}: checkout: moving from test to main
53f52a5 HEAD@{1}: commit: versão 1.2
```

O checkout descartou as alterações **não commitadas** e substituiu ficheiros pelo
conteúdo de `main`. Não foi um commit nem um reset: foi uma mudança de branch.

## Perdido pelo checkout

| Item | Antes | Depois |
|---|---|---|
| Código modificado | 18 ficheiros modificados + módulos auxiliares (35 `.py` restaurados no total) | versões de `main` |
| `config/user_settings.json` | existia (modelo `Qwen3.6:27b`) | removido |
| `sounds/` | 56 ficheiros de efeitos/música | pasta vazia |
| Análise do livro | **3 583 494 bytes**, 12 004 segmentos, 78 personagens, criada 2026-07-15 11:03, `qwen3:32b` | **397 915 bytes**, 1 360 segmentos, 91 personagens, criada 2026-06-09, `qwen2.5:14b` |
| `.vscode/extensions.json` | existia | removido (reposto a partir de `test`) |
| `3.9.0` | log acidental do pip | removido (não reposto de propósito) |

A análise não estava commitada e não existe em nenhum branch do Git. Também não há
shadow copies em `L:` (`vssadmin list shadows /for=L:` → *No items found*).

## Recuperado

As 66 edições de ficheiros estavam guardadas na base de dados local do Freebuff
(`desktop-v2.db`, mensagem 194). Foram reproduzidas sobre a árvore do branch `test`
e verificadas:

- 35 ficheiros `.py` restaurados no working tree;
- `config/user_settings.json` recriado com `Qwen3.6:27b`;
- 56 ficheiros de `sounds/` restaurados a partir do branch `test`;
- `.vscode/extensions.json` reposto a partir do branch `test`.

Verificação:

```
compileall ................................ OK
imports de todos os módulos .............. OK
18/18 testes de regressão ................ OK
```

O branch atual continua a ser **`main`**. As alterações estão **não commitadas**.
Backups do estado de `main`: `e2e_eval/main_head.tar` e `e2e_eval/main_backup/`.
Código reconstruído (para comparação): `e2e_eval/restored/`.

## Ainda em falta

1. **A análise de 3,5 MB** é o único dado insubstituível. Sem ela não é possível
   retomar a geração nem comparar o capítulo com o audiobook antigo por índice.
   Opções: Restauração do sistema/Histórico de Ficheiros, cópia de segurança
   externa, ou reanalisar o EPUB (o caminho original
   `L:\livros\Theodore Dreiser\...` já não existe).
2. **O e2e ficou incompleto:** foram gerados 116 segmentos antes de parar os
   workers. A comparação de voz/duração nesses segmentos é estável, mas **não é
   uma prova válida** porque o cache/audiobook antigo e a análise perdida não
   estão alinhados no mesmo índice (ex.: índice 123 tem texto longo no cache
   antigo e uma fala curta na análise de julho). É preciso recuperar a análise
   ou alinhar por texto/áudio antes de repetir.

## Como evitar de novo

- Commitar ou criar um stash antes de trocar de branch.
- Não manter a única cópia da análise em `analyses/` sem backup.
- O `.gitignore` já exclui `analyses/`; isso protege o Git, mas também significa
  que o Git não a recupera.
