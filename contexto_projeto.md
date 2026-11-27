# Contexto do Projeto – Análise de Molas Nosag (zigue-zague) em PLA impresso 3D

> Documento de transferência de contexto para continuar o trabalho em outra IA.
> Atualizado em 27/11/2026.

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
| `projetoMola.py` | **Atualizado.** Projeto inverso (`k = 0,07 kgf/mm`, ductilidade `20 %`), validação externa com 4 molas inéditas e gráficos. |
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

### 5.2 No `projetoMola.py` (projeto inverso com todos os limites e validação externa)
- **Limites dos parâmetros estudados:** `h`: 1,5–3,0 mm; `t`: 4,0–10,0 mm; `L` e `Ltot`: 6,0–45,0 mm; `C`: 10,0–200,0 mm; `n`: 3 a 5 espiras.
- **Rigidez (log, com n):** `rigidez = 0,4980 · h^1,53 · t^1,06 / (L^1,53 · n^0,82)`.
  - **Treino (15 molas):** R² = **0,9975** | erro LOO = **±0,0043 kgf/mm**.
  - **Validação externa (4 molas inéditas):** R² = **0,9888** | RMSE = **±0,0049 kgf/mm** | MAPE = **6,5 %**.
- **Ductilidade (linear):** `dutilidade = 0,8922 − 0,2523·h + 0,0082·L`.
  - **Treino (15 molas):** R² = **0,6349** | erro LOO = **±0,1469** (±14,7 p.p.).
  - **Validação externa (4 molas inéditas):** R² = **0,5950** | RMSE = **±0,1429** (±14,3 p.p.).
- **Modelos geométricos dependentes (C, Ltot e massa m):** na geometria da mola Nosag, `C` e `Ltot` são fortemente colineares com `h`, `L` e `n` (VIF > 100), não sendo variáveis independentes de projeto:
  - **Comprimento `C`:** `C = 13,47 · n · h` (R² treino = 0,9801; LOO = **±7,61 mm** | R² ext = 0,9142; RMSE ext = **±9,06 mm**).
  - **Largura total `Ltot`:** `Ltot = −1,02 + 1,02·L + 8,10·h` (R² treino = 0,9946; LOO = **±1,11 mm** | R² ext = 0,9823; RMSE ext = **±1,77 mm**).
  - **Massa `m`:** modelo de potência em `(h, t, L, n)` (R² treino = 0,9354; LOO = **±2,43 g** | R² ext = 0,9510; RMSE ext = **±1,49 g**).
- **Validação externa (aferição com 4 molas inéditas de outro grupo — divisão 79 % treino / 21 % teste):**
  - Ids **9, 26, 44 e 84** (nunca usadas no ajuste): erros de rigidez entre −9,7 % e +6,2 % (MAPE = 6,5 %); na ductilidade, erros de −4,2 p.p. (Id 9), −20,4 p.p. (Id 26), −18,8 p.p. (Id 44) e +5,3 p.p. (Id 84, `h = 3,31 mm`, real 19,5 % vs. previsto 24,8 %).
- **Busca:** grade dentro dos limites (`h` 1,5–3,0 a cada 0,05; `t` 4–10 a cada 0,5; `L` 6–45 a cada 0,5; `n` 3, 4 ou 5), filtrada para respeitar `6 ≤ Ltot ≤ 45 mm` e `10 ≤ C ≤ 200 mm`. Quando há candidatos com erro combinado < 2 % nos dois alvos, desempata pela menor distância normalizada aos ensaios. Quando nenhum candidato atinge < 2 % nos dois alvos dentro dos limites (caso do novo alvo `0,07 / 20 %`), **prioriza atingir a rigidez (±2 %, modelo mais preciso) dentro da faixa ensaiada de `L` e minimiza o erro na ductilidade** (desempate por distância aos ensaios).

## 6. Resultado: mola recomendada (alvo k = 0,07 kgf/mm e ductilidade de 20 %)
*(O alvo foi atualizado de `k = 0,055 kgf/mm` e `35 %` — cuja recomendação anterior era `h=2,80 / t=5,0 / L=20,0 / n=3` — para **`k = 0,07 kgf/mm` e `20 %`**.)*

| h | t | L | n | Ltot (prev.) | C (prev.) | m (prev.) |
|---|---|---|---|---|---|---|
| **3,00 mm** | **4,0 mm** | **15,5 mm** | **3** | **39,1 ± 1,1 mm** | **121,3 ± 7,6 mm** | **7,4 ± 2,4 g** |

- **Rigidez prevista:** **0,0709 ± 0,0043 kgf/mm** (alvo: `0,07 kgf/mm`; erro `+1,3 %`).
- **Ductilidade prevista:** **26,3 ± 14,7 %** (alvo: `20 %`; +6,3 p.p. acima do alvo — dentro dos limites de projeto `h ≤ 3,0 mm` e `L ≥ 14,9 mm`, é a combinação que chega mais perto de 20 % mantendo `k` dentro de ±2 %).
- Todos os parâmetros respeitam os limites estudados (`h` e `t` ficam exatamente nas bordas `3,00 mm` e `4,0 mm`; `L`, `Ltot` e `C` ficam com folga dentro da faixa ensaiada).
- **Mola ensaiada mais parecida:** **Id 101** (`h=2,98 / t=5,94 / L=14,90 / n=3 / Ltot=39,22 / C=122,98`, `k=0,1183`, `a=21 %`).
- **Alternativas válidas dentro de todos os limites (por número de espiras):**
  - `n = 4`: `h = 3,00 / t = 5,0 / L = 15,5` → `Ltot ≈ 39,1 mm`, `C ≈ 161,7 mm`, `m ≈ 9,9 g` (`k = 0,0710`, `a = 26,3 %`).
  - `n = 5`: `h = 2,95 / t = 6,0 / L = 15,5` → `Ltot ≈ 38,7 mm`, `C ≈ 198,8 mm`, `m ≈ 12,4 g` (`k = 0,0699`, `a = 27,6 %`).

## 7. Discussão sobre o R² baixo da ductilidade (já conversado)
- A geometria é definida pela rigidez (confiável: R² treino = 0,9975 e R² externo = 0,9888). A ductilidade é uma estimativa.
- A ductilidade é uma propriedade de falha e depende de fatores da impressão que não foram medidos (adesão entre camadas, vazios, temperatura, umidade). R² entre 0,6 e 0,7 é comum nesse caso (treino = 0,6349; teste externo = 0,5950).
- Os maiores resíduos no treino são das molas 1 (+0,26) e 48 (+0,25), ambas de fio fino. Sem a mola 48, o erro LOO cai para 0,128.
- **Perto da mola recomendada (`h ≈ 3 mm`, molas 43, 101, 107, 113, 122), o erro local é de cerca de ±0,07**, e o modelo superestimou a ductilidade em 4 das 5 molas — comportamento confirmado também na validação externa pela mola **Id 84** (`h = 3,31 mm`, prevista 24,8 %, real 19,5 %, superestimada em +5,3 p.p.). Assim, embora o modelo preveja **26,3 %** para a mola recomendada, a expectativa real na região `h = 3,0 mm` fica próxima de **19 a 26 %**, bem aderente ao alvo de **20 %**.
- Texto sugerido para o relatório: o modelo de rigidez (R² treino = 0,998; R² externo = 0,989) define a geometria com segurança; o de ductilidade (R² treino = 0,635; R² externo = 0,595) explica a tendência principal, mas tem incerteza local de cerca de ±7 pontos na região de projeto (`h ≈ 3 mm`, onde tende a superestimar levemente) e deve ser confirmado em ensaio.

## 8. Pendências e próximos passos
1. **Confirmar a unidade da rigidez** (kgf/mm ou N/mm). Em conversas anteriores foi chamada de N/mm, mas os valores da planilha e o alvo de 0,07 só caem dentro dos dados se for kgf/mm. Acertar no relatório e nos títulos dos gráficos.
2. **Gerar de novo o mapa de calor** (C corrigido) e conferir no texto as frases sobre a influência de C.
3. Colocar na metodologia a nota sobre a correção do C da mola 1.
4. Incluir no relatório uma seção de **projeto inverso / previsão** com os modelos da seção 5.2, a aferição externa (4 molas inéditas + gráfico real × previsto), a mola recomendada (`h=3,00 / t=4,0 / L=15,5 / n=3`) e o gráfico rigidez × ductilidade (molas ensaiadas, alvo e recomendada com barras de erro).
5. Se possível, **imprimir e ensaiar a mola recomendada** (de preferência 3 unidades) para validar a previsão.
6. Opcional, já oferecido: mostrar no `projetoMola.py` o erro local (h ≈ 3 mm) ou adicionar uma opção para excluir a mola 48.

## 9. Observações técnicas
- O Python do `.venv` fica fora da pasta do projeto (`AppData\Local\Python\pythoncore-3.14-64`).
- Para rodar sem abrir janelas de gráfico: `$env:MPLBACKEND='Agg'` antes de `python script.py`.
- O `sheetAnalysis.py` imprime a regressão sempre; os gráficos e as tabelas descritivas só aparecem com `printTendency = True`.
