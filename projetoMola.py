# Projeto de uma nova mola a partir dos modelos de Regressão Linear Multivariável
# Objetivo: encontrar h, t, L, n (e prever Ltot, C e m) que levem a:
#   rigidez    k = 0.055 kgf/mm
#   dutilidade a = 35 % (0.35)
# respeitando todos os limites dos parâmetros estudados:
#   h        : 1.5 a 3.0 mm
#   t        : 4.0 a 10.0 mm
#   L, Ltot  : 6.0 a 45.0 mm
#   C        : 10.0 a 200.0 mm
#   n        : 3 a 5 espiras

# Carregamento das bibliotecas
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sb
import sklearn.linear_model as skmodel
import sklearn.metrics as skmetrics

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', '{:.4f}'.format)

# -------------------------------------------------------------------------------------------------
# Entrada de dados e limites do projeto
# -------------------------------------------------------------------------------------------------
data_df = pd.read_excel("Springs.xlsx", sheet_name="Página1", header=0, usecols="A:J", nrows=15)  # nrows=15: lê só as molas (ignora a legenda no fim da planilha)

k_alvo = 0.055   # rigidez desejada (kgf/mm - mesma unidade da planilha)
a_alvo = 0.35    # dutilidade desejada (35 %)

# Limites dos parâmetros estudados
h_min, h_max = 1.5, 3.0
t_min, t_max = 4.0, 10.0
L_min, L_max = 6.0, 45.0
Ltot_min, Ltot_max = 6.0, 45.0
C_min, C_max = 10.0, 200.0
n_valores = [3, 4, 5]

# -------------------------------------------------------------------------------------------------
# Modelo 1 - Rigidez (modelo de potência, linearizado com log)
# rigidez = C0 * h^bh * t^bt * L^bL * n^bn
# -------------------------------------------------------------------------------------------------
vars_k = ['h', 't', 'L', 'n']
X_k = np.log(data_df[vars_k])
Y_k = np.log(data_df['rigidez'])

modelo_k = skmodel.LinearRegression()
modelo_k.fit(X_k, Y_k)

c0 = np.exp(modelo_k.intercept_)
bh, bt, bL, bn = modelo_k.coef_
k_previsto = np.exp(modelo_k.predict(X_k))
R2_k = skmetrics.r2_score(data_df['rigidez'], k_previsto)

# -------------------------------------------------------------------------------------------------
# Modelo 2 - Dutilidade (modelo linear)
# dutilidade = a0 + ah*h + aL*L
# -------------------------------------------------------------------------------------------------
vars_a = ['h', 'L']
X_a = data_df[vars_a]
Y_a = data_df['dutilidade']

modelo_a = skmodel.LinearRegression()
modelo_a.fit(X_a, Y_a)

a0 = modelo_a.intercept_
ah, aL = modelo_a.coef_
a_previsto = modelo_a.predict(X_a)
R2_a = skmetrics.r2_score(Y_a, a_previsto)

# -------------------------------------------------------------------------------------------------
# Modelos geométricos dependentes (C, Ltot e massa m)
# Na mola Nosag, C e Ltot não são variáveis livres: derivam da geometria de h, L e n.
# -------------------------------------------------------------------------------------------------
# Modelo 3 - Comprimento da mola C = k_C * (n * h)
X_C = (data_df['n'] * data_df['h']).to_frame('n_h')
Y_C = data_df['C']
modelo_C = skmodel.LinearRegression(fit_intercept=False)
modelo_C.fit(X_C, Y_C)
k_C = modelo_C.coef_[0]
R2_C = skmetrics.r2_score(Y_C, modelo_C.predict(X_C))

# Modelo 4 - Largura total Ltot = l0 + lL*L + lh*h
vars_Ltot = ['L', 'h']
X_Ltot = data_df[vars_Ltot]
Y_Ltot = data_df['Ltot']
modelo_Ltot = skmodel.LinearRegression()
modelo_Ltot.fit(X_Ltot, Y_Ltot)
l0 = modelo_Ltot.intercept_
lL, lh = modelo_Ltot.coef_
R2_Ltot = skmetrics.r2_score(Y_Ltot, modelo_Ltot.predict(X_Ltot))

# Modelo 5 - Massa estimada m (modelo de potência em h, t, L, n)
X_m = np.log(data_df[vars_k])
Y_m = np.log(data_df['m'])
modelo_m = skmodel.LinearRegression()
modelo_m.fit(X_m, Y_m)
R2_m = skmetrics.r2_score(data_df['m'], np.exp(modelo_m.predict(X_m)))

# -------------------------------------------------------------------------------------------------
# Validação "deixa um de fora" (Leave-One-Out)
# Cada mola é retirada do ajuste e prevista pelo modelo treinado com as outras 14.
# Isso mostra o erro esperado ao prever uma mola NOVA.
# -------------------------------------------------------------------------------------------------
erros_k, erros_a, erros_C, erros_Ltot, erros_m = [], [], [], [], []
for i in range(len(data_df)):
    treino = data_df.index != i

    m_k = skmodel.LinearRegression().fit(X_k[treino], Y_k[treino])
    erros_k.append(data_df['rigidez'][i] - np.exp(m_k.predict(X_k[~treino]))[0])

    m_a = skmodel.LinearRegression().fit(X_a[treino], Y_a[treino])
    erros_a.append(data_df['dutilidade'][i] - m_a.predict(X_a[~treino])[0])

    m_C = skmodel.LinearRegression(fit_intercept=False).fit(X_C[treino], Y_C[treino])
    erros_C.append(data_df['C'][i] - m_C.predict(X_C[~treino])[0])

    m_Ltot = skmodel.LinearRegression().fit(X_Ltot[treino], Y_Ltot[treino])
    erros_Ltot.append(data_df['Ltot'][i] - m_Ltot.predict(X_Ltot[~treino])[0])

    m_m = skmodel.LinearRegression().fit(X_m[treino], Y_m[treino])
    erros_m.append(data_df['m'][i] - np.exp(m_m.predict(X_m[~treino]))[0])

erro_k = np.sqrt(np.mean(np.square(erros_k)))
erro_a = np.sqrt(np.mean(np.square(erros_a)))
erro_C = np.sqrt(np.mean(np.square(erros_C)))
erro_Ltot = np.sqrt(np.mean(np.square(erros_Ltot)))
erro_m = np.sqrt(np.mean(np.square(erros_m)))

# -------------------------------------------------------------------------------------------------
# Geração de molas candidatas (dentro de TODOS os limites estudados)
# -------------------------------------------------------------------------------------------------
h_valores = np.arange(h_min, h_max + 0.01, 0.05)   # espessura do fio (mm)
t_valores = np.arange(t_min, t_max + 0.01, 0.5)    # altura da mola (mm)
L_valores = np.arange(L_min, L_max + 0.01, 0.5)    # comprimento do passo (mm)

h_grade, t_grade, L_grade, n_grade = np.meshgrid(h_valores, t_valores, L_valores, n_valores)
candidatos = pd.DataFrame({
    'h': h_grade.ravel(),
    't': t_grade.ravel(),
    'L': L_grade.ravel(),
    'n': n_grade.ravel()
})

# Previsão das dimensões dependentes (Ltot, C) e da massa (m)
candidatos['Ltot_prev'] = modelo_Ltot.predict(candidatos[vars_Ltot])
candidatos['C_prev'] = modelo_C.predict((candidatos['n'] * candidatos['h']).to_frame('n_h'))
candidatos['m_prev'] = np.exp(modelo_m.predict(np.log(candidatos[vars_k])))

# Filtra candidatos para respeitar os limites de Ltot (6 a 45 mm) e C (10 a 200 mm)
dentro_limites = (
    (candidatos['Ltot_prev'] >= Ltot_min) & (candidatos['Ltot_prev'] <= Ltot_max) &
    (candidatos['C_prev'] >= C_min) & (candidatos['C_prev'] <= C_max)
)
candidatos = candidatos[dentro_limites].copy()

# Previsão de rigidez e dutilidade
candidatos['k_prev'] = np.exp(modelo_k.predict(np.log(candidatos[vars_k])))
candidatos['a_prev'] = modelo_a.predict(candidatos[vars_a])

# Erro relativo de cada candidato em relação aos dois objetivos
candidatos['erro_k_%'] = 100 * (candidatos['k_prev'] - k_alvo) / k_alvo
candidatos['erro_a_%'] = 100 * (candidatos['a_prev'] - a_alvo) / a_alvo
candidatos['erro_total'] = np.sqrt(candidatos['erro_k_%'] ** 2 + candidatos['erro_a_%'] ** 2)

# Critério de desempate: entre as molas que atingem o alvo, escolher a mais PARECIDA
# com as molas já ensaiadas (evita extrapolação).
ensaios = data_df[vars_k]
faixa = ensaios.max() - ensaios.min()

dist_min = np.full(len(candidatos), np.inf)
id_proximo = np.zeros(len(candidatos), dtype=int)
for i in range(len(ensaios)):
    d = np.sqrt((((candidatos[vars_k] - ensaios.iloc[i]) / faixa) ** 2).sum(axis=1)).to_numpy()
    mais_perto = d < dist_min
    dist_min[mais_perto] = d[mais_perto]
    id_proximo[mais_perto] = data_df['Id'][i]
candidatos['dist_ensaio'] = dist_min
candidatos['Id_proximo'] = id_proximo

# Candidatos que atingem os dois alvos com erro < 2 %, ordenados pela proximidade aos ensaios
viaveis = candidatos[candidatos['erro_total'] < 2.0]
melhores = viaveis.sort_values('dist_ensaio').head(10)
melhor = melhores.iloc[0]

# Melhor opção para cada número de espiras
melhor_por_n = viaveis.loc[viaveis.groupby('n')['dist_ensaio'].idxmin()]

# -------------------------------------------------------------------------------------------------
# Apresentação dos resultados
# -------------------------------------------------------------------------------------------------
print("=" * 80)
print("                      MODELOS AJUSTADOS (REGRESSÃO LINEAR)")
print("=" * 80)
print(f"1) Rigidez    : k = {c0:.4f} * h^{bh:.2f} * t^{bt:.2f} / (L^{-bL:.2f} * n^{-bn:.2f})")
print(f"                R² = {R2_k:.4f}  |  erro LOO = ±{erro_k:.4f} kgf/mm")
print(f"2) Dutilidade : a = {a0:.4f} {ah:+.4f}*h {aL:+.4f}*L")
print(f"                R² = {R2_a:.4f}  |  erro LOO = ±{erro_a:.4f}")
print(f"3) Comp. (C)  : C = {k_C:.2f} * n * h")
print(f"                R² = {R2_C:.4f}  |  erro LOO = ±{erro_C:.2f} mm")
print(f"4) Larg. Ltot : Ltot = {l0:.2f} {lL:+.2f}*L {lh:+.2f}*h")
print(f"                R² = {R2_Ltot:.4f}  |  erro LOO = ±{erro_Ltot:.2f} mm")
print(f"5) Massa (m)  : modelo potência em (h, t, L, n)")
print(f"                R² = {R2_m:.4f}  |  erro LOO = ±{erro_m:.2f} g")

cols_exibir = ['h', 't', 'L', 'n', 'Ltot_prev', 'C_prev', 'm_prev', 'k_prev', 'a_prev', 'erro_total', 'Id_proximo']

print("\n" + "=" * 80)
print(f"  10 MELHORES MOLAS DENTRO DOS LIMITES (k = {k_alvo} kgf/mm, a = {a_alvo * 100:.0f} %)")
print("=" * 80)
print(melhores[cols_exibir].to_string(index=False))

print("\n" + "=" * 80)
print("            MELHOR OPÇÃO DENTRO DOS LIMITES POR NÚMERO DE ESPIRAS")
print("=" * 80)
print(melhor_por_n[cols_exibir].to_string(index=False))

print("\n" + "=" * 80)
print("                          MOLA RECOMENDADA")
print("=" * 80)
print(f"  Parâmetros de projeto (livres):")
print(f"    h (espessura do fio)   : {melhor['h']:.2f} mm   (limite: {h_min} a {h_max} mm)")
print(f"    t (altura da mola)     : {melhor['t']:.1f} mm    (limite: {t_min} a {t_max} mm)")
print(f"    L (comprimento passo)  : {melhor['L']:.1f} mm   (limite: {L_min} a {L_max} mm)")
print(f"    n (número de espiras)  : {melhor['n']:.0f}        (limite: 3 a 5)")
print(f"  Parâmetros geométricos derivados (previstos):")
print(f"    Ltot (largura total)   : {melhor['Ltot_prev']:.1f} ± {erro_Ltot:.1f} mm  (limite: {Ltot_min} a {Ltot_max} mm)")
print(f"    C (comprimento mola)   : {melhor['C_prev']:.1f} ± {erro_C:.1f} mm (limite: {C_min} a {C_max} mm)")
print(f"    m (massa estimada)     : {melhor['m_prev']:.1f} ± {erro_m:.1f} g")
print(f"  Propriedades mecânicas previstas:")
print(f"    Rigidez (k)            : {melhor['k_prev']:.4f} ± {erro_k:.4f} kgf/mm  (alvo: {k_alvo})")
print(f"    Dutilidade (a)         : {melhor['a_prev'] * 100:.1f} ± {erro_a * 100:.1f} %     (alvo: {a_alvo * 100:.0f} %)")
print(f"  Mola ensaiada mais parecida: Id {melhor['Id_proximo']:.0f}")

# Gráfico: molas ensaiadas x alvo x mola recomendada
sb.set_theme(style="whitegrid", font_scale=1.05)
plt.figure(figsize=(7.5, 5))
sb.scatterplot(data=data_df, x='rigidez', y='dutilidade', color='#94a3b8', s=80, edgecolor='black', label='Molas ensaiadas')
for _, linha in data_df.iterrows():
    plt.annotate(int(linha['Id']), (linha['rigidez'], linha['dutilidade']), textcoords="offset points", xytext=(5, 4), fontsize=8)
plt.scatter(k_alvo, a_alvo, marker='*', s=350, color='#dc2626', edgecolor='black', label='Alvo (k=0,055; a=35%)', zorder=5)
plt.errorbar(melhor['k_prev'], melhor['a_prev'], xerr=erro_k, yerr=erro_a, fmt='o', color='#2563eb',
             ecolor='#2563eb', capsize=5, markersize=9, label='Mola recomendada (± erro LOO)', zorder=4)
plt.title("Projeto da Mola: Rigidez x Dutilidade", fontweight='bold', pad=12)
plt.xlabel("Rigidez (kgf/mm)")
plt.ylabel("Dutilidade")
plt.legend()
plt.tight_layout()
plt.show()
