# Previsão das Características Geométricas de Novas Molas (Seção 5)
# Dadas apenas a rigidez (k) e a ductilidade (a) de duas novas molas informadas
# pelo professor, estima h, t, L, n, Ltot, C e m com os modelos do projeto.

# Carregamento das bibliotecas
import os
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
# Entrada de dados da planilha (15 molas ensaiadas)
# -------------------------------------------------------------------------------------------------
data_df = pd.read_excel("Springs.xlsx", sheet_name="Página1", header=0, usecols="A:J", nrows=15)

# -------------------------------------------------------------------------------------------------
# Ajuste dos 5 modelos da Seção 3.2 (principais e complementares)
# -------------------------------------------------------------------------------------------------
# Modelos principais: Rigidez (log-log) e Dutilidade (linear)
vars_k = ['h', 't', 'L', 'n']
X_k = np.log(data_df[vars_k])
Y_k = np.log(data_df['rigidez'])
modelo_k = skmodel.LinearRegression().fit(X_k, Y_k)

vars_a = ['h', 'L']
X_a = data_df[vars_a]
Y_a = data_df['dutilidade']
modelo_a = skmodel.LinearRegression().fit(X_a, Y_a)

# Modelos complementares: C, Ltot e massa m
X_C = (data_df['n'] * data_df['h']).to_frame('n_h')
Y_C = data_df['C']
modelo_C = skmodel.LinearRegression(fit_intercept=False).fit(X_C, Y_C)

vars_Ltot = ['L', 'h']
X_Ltot = data_df[vars_Ltot]
Y_Ltot = data_df['Ltot']
modelo_Ltot = skmodel.LinearRegression().fit(X_Ltot, Y_Ltot)

X_m = np.log(data_df[vars_k])
Y_m = np.log(data_df['m'])
modelo_m = skmodel.LinearRegression().fit(X_m, Y_m)

# Validação Leave-One-Out (LOO) para estimar incerteza de cada modelo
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
# Molas disponibilizadas pelo professor
# -------------------------------------------------------------------------------------------------
novas_molas = [
    {'nome': 'Mola 1', 'k_alvo': 0.0279, 'a_alvo': 0.516, 'n_fixo': 4},
    {'nome': 'Mola 2', 'k_alvo': 0.0087, 'a_alvo': 0.606, 'n_fixo': 6},
]

# -------------------------------------------------------------------------------------------------
# Geração da grade de geometrias candidatas dentro da faixa ensaiada (n inclui 6)
# -------------------------------------------------------------------------------------------------
h_valores = np.arange(1.5, 3.01, 0.05)
t_valores = np.arange(4.0, 10.01, 0.5)
L_valores = np.arange(14.0, 40.01, 0.5)
n_valores = [3, 4, 5, 6]

h_grade, t_grade, L_grade, n_grade = np.meshgrid(h_valores, t_valores, L_valores, n_valores)
candidatos = pd.DataFrame({
    'h': h_grade.ravel(),
    't': t_grade.ravel(),
    'L': L_grade.ravel(),
    'n': n_grade.ravel(),
})

candidatos['Ltot_prev'] = modelo_Ltot.predict(candidatos[vars_Ltot])
candidatos['C_prev'] = modelo_C.predict((candidatos['n'] * candidatos['h']).to_frame('n_h'))
candidatos['m_prev'] = np.exp(modelo_m.predict(np.log(candidatos[vars_k])))

# Filtra apenas pelo limite de comprimento C (10 a 200 mm)
candidatos = candidatos[(candidatos['C_prev'] >= 10.0) & (candidatos['C_prev'] <= 200.0)].copy()

candidatos['k_prev'] = np.exp(modelo_k.predict(np.log(candidatos[vars_k])))
candidatos['a_prev'] = modelo_a.predict(candidatos[vars_a])

# Distância normalizada de cada candidata às molas já ensaiadas na planilha (em h, t, L)
vars_dist = ['h', 't', 'L']
ensaios = data_df[vars_dist]
faixa = ensaios.max() - ensaios.min()

dist_min = np.full(len(candidatos), np.inf)
id_proximo = np.zeros(len(candidatos), dtype=int)
for i in range(len(ensaios)):
    d = np.sqrt((((candidatos[vars_dist] - ensaios.iloc[i]) / faixa) ** 2).sum(axis=1)).to_numpy()
    mais_perto = d < dist_min
    dist_min[mais_perto] = d[mais_perto]
    id_proximo[mais_perto] = data_df['Id'][i]
candidatos['dist_ensaio'] = dist_min
candidatos['Id_proximo'] = id_proximo

# -------------------------------------------------------------------------------------------------
# Busca das características previstas para Mola 1 e Mola 2
# -------------------------------------------------------------------------------------------------
resumo_melhores = []
cols_exibir = ['h', 't', 'L', 'n', 'Ltot_prev', 'C_prev', 'm_prev', 'k_prev', 'a_prev', 'erro_total', 'Id_proximo']

for item in novas_molas:
    nome = item['nome']
    kt = item['k_alvo']
    at = item['a_alvo']

    # Mola mais parecida na base histórica no espaço (rigidez, dutilidade)
    hist = data_df.copy()
    hist['err_k_%'] = 100 * (hist['rigidez'] - kt) / kt
    hist['err_a_%'] = 100 * (hist['dutilidade'] - at) / at
    hist['score'] = np.sqrt(hist['err_k_%'] ** 2 + hist['err_a_%'] ** 2)
    parecida_hist = hist.sort_values('score').iloc[0]

    # Erro combinado na grade de candidatos (filtrando pelo número de espiras conhecido)
    cand = candidatos[candidatos['n'] == item['n_fixo']].copy()
    cand['erro_k_%'] = 100 * (cand['k_prev'] - kt) / kt
    cand['erro_a_%'] = 100 * (cand['a_prev'] - at) / at
    cand['erro_total'] = np.sqrt(cand['erro_k_%'] ** 2 + cand['erro_a_%'] ** 2)

    viaveis = cand[cand['erro_total'] < 1.0]
    if len(viaveis) == 0:
        viaveis = cand[cand['erro_total'] < 2.0]

    top5 = viaveis.sort_values('dist_ensaio').head(5)
    melhor = top5.iloc[0]

    resumo_melhores.append({
        'Mola': nome,
        'k_info': kt,
        'a_info_%': at * 100,
        'h (mm)': melhor['h'],
        't (mm)': melhor['t'],
        'L (mm)': melhor['L'],
        'n': int(melhor['n']),
        'Ltot (mm)': melhor['Ltot_prev'],
        'C (mm)': melhor['C_prev'],
        'm (g)': melhor['m_prev'],
        'k_prev': melhor['k_prev'],
        'a_prev_%': melhor['a_prev'] * 100,
        'Id_hist_prox': int(parecida_hist['Id']),
    })

    print("=" * 88)
    print(f"  {nome.upper()} (k = {kt:.4f} kgf/mm | a = {at * 100:.1f} %)")
    print("=" * 88)
    print(f"Mola histórica mais próxima em (k, a): Id {int(parecida_hist['Id'])} "
          f"(h={parecida_hist['h']:.2f}, t={parecida_hist['t']:.2f}, L={parecida_hist['L']:.2f}, "
          f"n={int(parecida_hist['n'])}, k={parecida_hist['rigidez']:.4f}, a={parecida_hist['dutilidade'] * 100:.1f}%)")
    print("\nTop 5 geometrias previstas (erro < 1 % ou 2 %, ordenadas por proximidade aos ensaios):")
    print(top5[cols_exibir].to_string(index=False))
    print("\nPrevisão principal:")
    print(f"  h = {melhor['h']:.2f} mm | t = {melhor['t']:.1f} mm | L = {melhor['L']:.1f} mm | n = {int(melhor['n'])}")
    print(f"  Ltot = {melhor['Ltot_prev']:.1f} ± {erro_Ltot:.1f} mm | "
          f"C = {melhor['C_prev']:.1f} ± {erro_C:.1f} mm | "
          f"m = {melhor['m_prev']:.1f} ± {erro_m:.1f} g")
    print(f"  k_prev = {melhor['k_prev']:.4f} ± {erro_k:.4f} kgf/mm | "
          f"a_prev = {melhor['a_prev'] * 100:.1f} ± {erro_a * 100:.1f} %")

print("\n" + "=" * 88)
print("                       RESUMO CONSOLIDADO DAS PREVISÕES")
print("=" * 88)
print(pd.DataFrame(resumo_melhores).to_string(index=False))

# -------------------------------------------------------------------------------------------------
# Gráfico: Posição das 2 novas molas frente à base histórica (Rigidez x Ductilidade)
# -------------------------------------------------------------------------------------------------
pasta_saida = "graficos_validacao"
os.makedirs(pasta_saida, exist_ok=True)

sb.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8

offsets_hist = {
    1: (6, 4),
    2: (6, 4),
    4: (6, 4),
    43: (6, -8),
    48: (6, -4),
    64: (5, -13),
    82: (-8, -15),
    94: (6, 4),
    101: (6, 4),
    105: (-2, 9),
    107: (-24, 5),
    111: (7, 6),
    112: (-24, -10),
    113: (6, -8),
    122: (6, -4),
}

plt.figure(figsize=(8.0, 5.4))

# Base histórica (destacando Id 111 e Id 112)
outras = data_df[~data_df['Id'].isin([111, 112])]
destaques = data_df[data_df['Id'].isin([111, 112])]

plt.scatter(outras['rigidez'], outras['dutilidade'] * 100, color="#94a3b8", edgecolor="black",
            s=75, label="Base histórica (15 molas)", zorder=3)
plt.scatter(destaques['rigidez'], destaques['dutilidade'] * 100, color="#475569", edgecolor="black",
            s=95, label="Referências próximas (Id 111 e Id 112)", zorder=4)

for _, linha in data_df.iterrows():
    id_mola = int(linha['Id'])
    dx_txt, dy_txt = offsets_hist.get(id_mola, (5, 4))
    peso = "bold" if id_mola in (111, 112) else "normal"
    plt.annotate(str(id_mola), (linha['rigidez'], linha['dutilidade'] * 100),
                 textcoords="offset points", xytext=(dx_txt, dy_txt),
                 fontsize=8.5, fontweight=peso, color="#1e293b")

# Novas molas disponibilizadas pelo professor
m1_k, m1_a = novas_molas[0]['k_alvo'], novas_molas[0]['a_alvo'] * 100
m2_k, m2_a = novas_molas[1]['k_alvo'], novas_molas[1]['a_alvo'] * 100

plt.scatter([m1_k], [m1_a], marker="*", s=340, color="#2563eb", edgecolor="black",
            label="Mola 1 (n=4; 0,0279 kgf/mm; 51,6 %)", zorder=6)
plt.scatter([m2_k], [m2_a], marker="D", s=120, color="#dc2626", edgecolor="black",
            label="Mola 2 (n=6; 0,0087 kgf/mm; 60,6 %)", zorder=6)

plt.annotate(
    "Mola 1 (n=4)\n(0,0279 kgf/mm; 51,6 %)",
    xy=(m1_k, m1_a),
    xytext=(0.062, 46.5),
    fontsize=9,
    fontweight="bold",
    color="#1e3a8a",
    arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.2, shrinkA=2, shrinkB=7),
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bfdbfe", alpha=0.95),
    zorder=7,
)

plt.annotate(
    "Mola 2 (n=6)\n(0,0087 kgf/mm; 60,6 %)",
    xy=(m2_k, m2_a),
    xytext=(0.028, 72.5),
    fontsize=9,
    fontweight="bold",
    color="#991b1b",
    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, shrinkA=2, shrinkB=7),
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fecaca", alpha=0.95),
    zorder=7,
)

plt.title("Novas Molas Disponibilizadas × Base Experimental (Rigidez × Ductilidade)", fontweight="bold", pad=12)
plt.xlabel("Rigidez (kgf/mm)")
plt.ylabel("Ductilidade (%)")
plt.xlim(-0.005, 0.215)
plt.ylim(12, 105)
plt.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig(os.path.join(pasta_saida, "05_previsao_duas_molas.png"), dpi=300, bbox_inches="tight")
plt.show()
