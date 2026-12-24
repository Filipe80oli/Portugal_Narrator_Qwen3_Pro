# Relatório — análise de sons: individual vs lote

- Data: 2026-10-27 12:48
- Análise: `Contando Milagres - Nicholas Sparks.analysis.json`
- Modelo: `gemma3:27b` (num_ctx=16384)
- Amostra: 100 de 2959 segmentos com análise sonora, distribuídos por todo o livro
- Texto por segmento: individual 1500 chars · lote 700 chars (como em produção)
- GPU: NVIDIA GeForce RTX 3090, 24576 MiB

## Resultados

| Modo | Tempo total | s/segmento | Sons | Sons/seg | Segmentos com som | Efeitos voz | Música | Recall vs individual | Precisão |
|---|---|---|---|---|---|---|---|---|---|
| individual | 468.8 s | 4.69 | 156 | 1.56 | 57/100 | 7 | 35 | — | — |
| lote 4 | 246.3 s | 2.46 | 92 | 0.92 | 52/100 | 6 | 22 | 0.374 | 0.630 |
| lote 12 | 161.0 s | 1.61 | 55 | 0.55 | 37/100 | 3 | 11 | 0.239 | 0.673 |

## Leitura

- **lote 4**: 1.9x mais rápido, mas deteta 92 sons contra 156 (59% do total); recall de 37% face ao individual; 14 segmentos ficaram sem som nenhum que o individual tinha.
- **lote 12**: 2.9x mais rápido, mas deteta 55 sons contra 156 (35% do total); recall de 24% face ao individual; 24 segmentos ficaram sem som nenhum que o individual tinha.

## Extrapolação para o livro inteiro

Com 2959 segmentos a analisar (os que passam o filtro):
- **individual**: 3h51 (3.9 h)
- **lote 4**: 2h01 (2.0 h)
- **lote 12**: 1h19 (1.3 h)

## Conclusão

- Manter o **individual** como padrão: é o único modo que preserva os cues sonoros que a mistura cinematográfica espera.
- Quem precisar de metade do tempo pode optar por `lote 4` (`SOUND_BATCH_SIZE=4`), aceitando ~40% menos sons.
- `lote 12` só compensa quando o objetivo é uma passagem rápida, não uma mistura rica.

## Controlo: o texto truncado é a causa?

O lote usa 700 caracteres por segmento e o individual 1500. Para isolar esse efeito, o mesmo lote 12 foi repetido com os 1500 caracteres: 55 sons, recall 24% e 1.62 s/segmento — praticamente igual ao lote com 700. **A perda vem do lote em si, não do texto truncado.**

## Segmentos onde o lote perdeu sons

- **#414** perdidos `brush, cafe, city_ambience, clock_ticking, traffic` · detetados `—`  
  «Era um pouco mais alto que a média e estava visivelmente em forma, com os ombros largos evidentes na camiseta preta simples. Mesmo sob o bri…»
- **#869** perdidos `forest, night, rain, wind, wood_creak` · detetados `—`  
  «O homem da cabana.…»
- **#4275** perdidos `cafe, clink, eating, restaurant_ambience` · detetados `—`  
  «Ela chegou a convidá-lo para ir à nossa casa durante o Natal, e Jasper notou que ele lançava olhares para Mary durante o jantar que pareciam…»
- **#4785** perdidos `exhale, sigh, tension, water_gurgle` · detetados `—`  
  «A garganta estava tão fechada que demorou um tempo excruciante para o tubo atingir a posição pretendida.…»
- **#0** perdidos `cafe, paper_rustle, typing` · detetados `—`  
  «A Editora Arqueiro agradece a sua escolha. Agora, você tem em mãos um dos nossos livros e pode ficar por dentro dos nossos lançamentos, ofer…»
- **#1181** perdidos `cafe, clock_ticking, murmur` · detetados `—`  
  «E, de repente, ele se viu pensando em uma das histórias da Bíblia que a enfermeira havia lido para ele, aquela em que Jesus alimentou toda a…»
- **#2373** perdidos `cafe, phone_ring, typing` · detetados `city_ambience`  
  «Não sabia, a não ser que deveria aceitar que o próximo passo era de Kaitlyn. Chega de aparecer do nada em lugares como a Pão Nosso de Cada D…»
- **#2971** perdidos `car_pass, city_ambience, traffic` · detetados `—`  
  «Como podem não vender mapas?…»
- **#3062** perdidos `door_close, sigh, traffic` · detetados `car_pass`  
  «Rememorou com carinho as horas que passara ensinando Mary a dirigir, o carro balançando para a frente e para trás enquanto ela tentava domin…»
- **#4357** perdidos `brush, clothes_rustle, paper_rustle` · detetados `—`  
  «Jasper lembrou-se de uma vez que Deborah passou a maquiagem de Audrey no rosto de Paul depois de enfiá-lo em um de seus vestidos antigos.…»

## Limitações

- O individual é tratado como referência; diferenças não são necessariamente erros, mas perdas sistemáticas são regressão.
- O individual também não é um padrão-ouro: em trechos de front-matter chegou a sugerir `cafe`/`typing`, e alguns ambientes parecem inventados. O lote perde também esses, o que não é necessariamente mau.
- O lote não paga aqui o fallback individual dos trechos que o modelo não devolve (em produção esse fallback existe e acrescenta tempo).
- Tempos medidos com o modelo já carregado em VRAM e a GPU livre.
