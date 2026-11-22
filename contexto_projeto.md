# Contexto do Projeto – Análise de Molas Nosag (zigue-zague) em PLA impresso 3D

> Documento de transferência de contexto para continuar o trabalho em outra IA.
> Atualizado em 21/11/2026.

## 1. Sobre o projeto
- Projeto acadêmico do **SENAI Roberto Mange (curso CSTADS, Ciência de Dados)**.
- Objetivo: analisar ensaios de tração cíclica (máquina Kratos) de molas do tipo **Nosag** impressas em **PLA** e entender como a geometria afeta a **rigidez** e a **ductilidade**.
- O aluno (Kauan) prefere **código simples, no estilo dos scripts existentes** (sem funções complexas) e **gráficos sóbrios** (tons de cinza e azul, sem paleta colorida). Responder em **português**.
- O relatório (Word/Docs) já tem: metodologia, Fig. 4 (boxplot geral), Fig. 5 (mapa de calor), trios de gráficos (boxplot, dispersão e histograma) para cada relação, seção de Resultados e Discussões e Conclusões.

## 2. Arquivos (pasta `spring-analysis-data-science`)
| Arquivo | Função |
|---|---|
| `Springs.xlsx` | Dados (aba "Página1", A1:J16). Na linha 19 há uma **legenda**, por isso os scripts leem com `nrows=15`. |
| `sheetAnalysis.py` | Estatística descritiva, filtro IQR, gráficos (dentro de `if printTendency:`, que hoje está `False`) e regressão de rigidez `f(L, h, t)`. |
| `projetoMola.py` | **Novo.** Projeto inverso: encontra h, t, L e n para atingir k = 0,055 kgf/mm e ductilidade de 35 %. |
| `analiseProfessor.py` | Script de referência do professor (estilo base). |
| `linear_regression/linearRegression_1.py` | Exercício de regressão (polyfit) da aula. |
| `requirements.txt` | Inclui agora `scikit-learn==1.9.1` e `scipy==1.18.1`. |

Ambiente: `.venv` com Python 3.14, pandas, numpy, seaborn, matplotlib, openpyxl e scikit-learn.

## 3. Dados (`Springs.xlsx`, 15 molas, C da mola 1 já corrigido)
Variáveis: h = espessura do fio (mm), t = altura da mola (mm), L = comprimento do passo (mm), n = número de espiras, Ltot = largura total, C = comprimento da mola, m = massa (g), rigidez (**kgf/mm**, unidade assumida), dutilidade (fração; 0,35 = 35 %).

| Id | h | t | L | n | Ltot | C | m | rigidez | dutilidade |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.20 | 10.00 | 15.00 | 3 | 31.40 | 80.02 | 9.3 | 0.1200 | 0.72 |
| 2 | 1.70 | 10.00 | 15.00 | 3 | 27.00 | 61.10 | 7.4 | 0.0760 | 0.63 |
| 4 | 1.60 | 5.00 | 15.00 | 3 | 27.10 | 61.10 | 3.8 | 0.0360 | 0.59 |
| 43 | 3.30 | 10.00 | 32.24 | 5 | 56.55 | 206.35 | 31.1 | 0.0430 | 0.42 |
| 48 | 1.70 | 4.00 | 32.00 | 3 | 43.95 | 61.45 | 5.5 | 0.0090 | 0.98 |
| 64 | 2.44 | 6.00 | 40.00 | 5 | 60.20 | 171.05 | 17.9 | 0.0120 | 0.58 |
| 82 | 2.01 | 8.02 | 31.85 | 4 | 47.80 | 110.06 | 8.9 | 0.0225 | 0.56 |
| 94 | 1.99 | 4.00 | 39.95 | 4 | 55.72 | 109.36 | 14.4 | 0.0067 | 0.81 |
| 101 | 2.98 | 5.94 | 14.90 | 3 | 39.22 | 122.98 | 8.5 | 0.1183 | 0.21 |
| 105 | 1.48 | 8.01 | 22.95 | 5 | 34.76 | 104.42 | 10.0 | 0.0180 | 0.58 |
| 107 | 2.95 | 9.94 | 14.92 | 3 | 38.58 | 122.93 | 13.8 | 0.1948 | 0.20 |
| 111 | 1.96 | 8.00 | 31.80 | 3 | 47.79 | 82.32 | 11.8 | 0.0283 | 0.53 |
| 112 | 1.44 | 4.01 | 22.85 | 5 | 34.80 | 102.98 | 5.2 | 0.0089 | 0.60 |
| 113 | 2.93 | 8.05 | 31.95 | 4 | 56.18 | 164.60 | 19.9 | 0.0383 | 0.33 |
| 122 | 2.98 | 5.95 | 40.00 | 5 | 63.95 | 205.80 | 20.9 | 0.0166 | 0.45 |

**Correção feita:** o C da mola 1 estava como 8,02 e foi corrigido para **80,02**. Justificativa: todas as outras molas seguem C ≈ 13,8·n·h (razão C/(n·h) entre 12,0 e 14,3); com 8,02 a razão era 1,22, e com 80,02 passa a ser 12,1. A mola foi descartada, então não dá para medir de novo. A correção não muda os modelos (C não é usado neles), só as correlações de C no mapa de calor (C×h: 0,70 → 0,79; C×m: 0,82 → 0,89; C×rigidez: −0,20 → −0,10). **O mapa de calor precisa ser gerado de novo para o relatório.**

## 4. Análise exploratória (resumo do que já está no relatório)
- Filtro IQR (1,5·IQR por coluna) no `sheetAnalysis.py` remove as molas 43, 48 e 107 (fica `cleaned_df`, com 12 molas). Os gráficos usam `cleaned_df` e a regressão usa as 15 molas.
- Correlações de Pearson usadas no relatório (dados filtrados):
  - **Rigidez:** L (−0,71), n (−0,70), t (+0,50), h (+0,29).
  - **Ductilidade:** h (−0,66); L, n e t próximos de 0. Rigidez × ductilidade = −0,27.
- Gráficos feitos (boxplot, dispersão e histograma estratificado): rigidez × n, rigidez × L, rigidez × t, ductilidade × h, ductilidade × L, além do boxplot geral (cinza `#cbd5e1`, contorno `#334155`).

## 5. Modelos de regressão
### 5.1 No `sheetAnalysis.py` (equação que está no relatório)
`ln(rigidez) = ln C0 + βL·ln L + βh·ln h + βt·ln t` → **rigidez = 0,4819 · h^1,56 · t^1,01 / L^1,84**
- R² (log) = 0,9760; R² (escala real) = 0,9906.
- Molas marcadas pelo IQR dos resíduos: 43 e 107 (resíduos pequenos, de cerca de ±0,01, são os extremos do lote e não erros).

### 5.2 No `projetoMola.py` (projeto inverso com todos os limites)
- **Limites dos parâmetros estudados:** `h`: 1,5–3,0 mm; `t`: 4,0–10,0 mm; `L` e `Ltot`: 6,0–45,0 mm; `C`: 10,0–200,0 mm; `n`: 3 a 5 espiras.
- **Rigidez (log, com n):** `rigidez = 0,4980 · h^1,53 · t^1,06 / (L^1,53 · n^0,82)`. R² = 0,9975. Erro LOO = **±0,0043 kgf/mm**.
- **Ductilidade (linear):** `dutilidade = 0,8922 − 0,2523·h + 0,0082·L`. R² = 0,6349. Erro LOO = **±0,1469**.
- **Modelos geométricos dependentes (C, Ltot e massa m):** na geometria da mola Nosag, `C` e `Ltot` são fortemente colineares com `h`, `L` e `n` (VIF > 100), não sendo variáveis independentes de projeto:
  - **Comprimento `C`:** `C = 13,47 · n · h` (R² = 0,9801; LOO = **±7,61 mm**).
  - **Largura total `Ltot`:** `Ltot = −1,02 + 1,02·L + 8,10·h` (R² = 0,9946; LOO = **±1,11 mm**).
  - **Massa `m`:** modelo de potência em `(h, t, L, n)` (R² = 0,9354; LOO = **±2,43 g**).
- **Busca:** grade dentro dos limites (`h` 1,5–3,0 a cada 0,05; `t` 4–10 a cada 0,5; `L` 6–45 a cada 0,5; `n` 3, 4 ou 5), filtrada para respeitar `6 ≤ Ltot ≤ 45 mm` e `10 ≤ C ≤ 200 mm`. Ficam as combinações com erro combinado < 2 % nos dois alvos. **Desempate:** combinação mais próxima de uma mola já ensaiada (distância normalizada), evitando extrapolação.

## 6. Resultado: mola recomendada (alvo k = 0,055 kgf/mm e ductilidade de 35 %)
*(A recomendação anterior `h=3,05 / t=8,5 / L=27 / n=4` foi descartada por violar `h ≤ 3,0 mm` e `Ltot ≤ 45 mm`, já que resultaria em `Ltot ≈ 51 mm`.)*

| h | t | L | n | Ltot (prev.) | C (prev.) | m (prev.) |
|---|---|---|---|---|---|---|
| **2,80 mm** | **5,0 mm** | **20,0 mm** | **3** | **42,0 ± 1,1 mm** | **113,2 ± 7,6 mm** | **9,2 ± 2,4 g** |

- Rigidez prevista: **0,0546 ± 0,0043 kgf/mm** (erro −0,68 % do alvo). Ductilidade prevista: **35,1 ± 14,7 %** (erro +0,15 % do alvo).
- Todos os parâmetros estão com folga dentro dos limites estudados e também dentro da faixa ensaiada em laboratório.
- Mola ensaiada mais parecida: **Id 101** (`h=2,98 / t=5,94 / L=14,90 / n=3 / Ltot=39,22 / C=122,98`, `k=0,1183`, `a=21 %`).
- Alternativas válidas dentro de todos os limites:
  - `n = 4`: `h = 2,85 / t = 7,0 / L = 22,0` → `Ltot ≈ 44,5 mm`, `C ≈ 153,6 mm`, `m ≈ 14,3 g` (`k = 0,0547`, `a = 35,4 %`).
  - `n = 5`: `h = 2,85 / t = 8,0 / L = 21,5` → `Ltot ≈ 44,0 mm`, `C ≈ 192,0 mm`, `m ≈ 17,4 g` (`k = 0,0544`, `a = 35,0 %`).

## 7. Discussão sobre o R² baixo da ductilidade (já conversado)
- A geometria é definida pela rigidez (confiável). A ductilidade é uma estimativa.
- A ductilidade é uma propriedade de falha e depende de fatores da impressão que não foram medidos (adesão entre camadas, vazios, temperatura, umidade). R² entre 0,6 e 0,7 é comum nesse caso.
- Os maiores resíduos são das molas 1 (+0,26) e 48 (+0,25), ambas de fio fino. Sem a mola 48, o erro LOO cai para 0,128 e a previsão da recomendada continua em cerca de 35 %.
- **Perto da mola recomendada (5 molas com h ≈ 3 mm: 43, 101, 107, 113, 122), o erro local é de cerca de ±0,07**, mas o modelo superestimou a ductilidade em 4 das 5. A expectativa real é de cerca de **28 a 35 %**.
- Texto sugerido para o relatório: o modelo de rigidez (R² = 0,998) define a geometria com segurança; o de ductilidade (R² = 0,63) explica a tendência principal, mas a ductilidade prevista de 35 % tem incerteza de cerca de ±7 pontos na região de projeto e deve ser confirmada em ensaio.

## 8. Pendências e próximos passos
1. **Confirmar a unidade da rigidez** (kgf/mm ou N/mm). Em conversas anteriores foi chamada de N/mm, mas o alvo de 0,055 só cai dentro dos dados se for kgf/mm. Acertar no relatório e nos títulos dos gráficos.
2. **Gerar de novo o mapa de calor** (C corrigido) e conferir no texto as frases sobre a influência de C.
3. Colocar na metodologia a nota sobre a correção do C da mola 1.
4. Incluir no relatório uma seção de **projeto inverso / previsão** com os modelos da seção 5.2, a mola recomendada e o gráfico rigidez × ductilidade (molas ensaiadas, alvo e recomendada com barras de erro).
5. Se possível, **imprimir e ensaiar a mola recomendada** (de preferência 3 unidades) para validar a previsão.
6. Opcional, já oferecido: mostrar no `projetoMola.py` o erro local (h ≈ 3 mm) ou adicionar uma opção para excluir a mola 48.

## 9. Observações técnicas
- O Python do `.venv` fica fora da pasta do projeto (`AppData\Local\Python\pythoncore-3.14-64`).
- Para rodar sem abrir janelas de gráfico: `$env:MPLBACKEND='Agg'` antes de `python script.py`.
- O `sheetAnalysis.py` imprime a regressão sempre; os gráficos e as tabelas descritivas só aparecem com `printTendency = True`.
