# Previsão de Rigidez e Ductilidade de Duas Novas Molas disponibilizadas pelo professor
# Dadas as características geométricas (h, t, L, n, Ltot, C) informadas pelo professor,
# prevê a rigidez (k), a ductilidade (a) e a massa estimada (m) com os modelos do projeto.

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
# Ajuste dos modelos principais (Rigidez e Ductilidade) e massa (m)
# -------------------------------------------------------------------------------------------------
vars_k = ['h', 't', 'L', 'n']
X_k = np.log(data_df[vars_k])
Y_k = np.log(data_df['rigidez'])
modelo_k = skmodel.LinearRegression().fit(X_k, Y_k)
R2_k = skmetrics.r2_score(data_df['rigidez'], np.exp(modelo_k.predict(X_k)))

vars_a = ['h', 'L']
X_a = data_df[vars_a]
Y_a = data_df['dutilidade']
modelo_a = skmodel.LinearRegression().fit(X_a, Y_a)
R2_a = skmetrics.r2_score(Y_a, modelo_a.predict(X_a))

X_m = np.log(data_df[vars_k])
Y_m = np.log(data_df['m'])
modelo_m = skmodel.LinearRegression().fit(X_m, Y_m)
R2_m = skmetrics.r2_score(data_df['m'], np.exp(modelo_m.predict(X_m)))

# Validação Leave-One-Out (LOO) para estimar a incerteza das previsões
erros_k, erros_a, erros_m = [], [], []
for i in range(len(data_df)):
    treino = data_df.index != i

    m_k = skmodel.LinearRegression().fit(X_k[treino], Y_k[treino])
    erros_k.append(data_df['rigidez'][i] - np.exp(m_k.predict(X_k[~treino]))[0])

    m_a = skmodel.LinearRegression().fit(X_a[treino], Y_a[treino])
    erros_a.append(data_df['dutilidade'][i] - m_a.predict(X_a[~treino])[0])

    m_m = skmodel.LinearRegression().fit(X_m[treino], Y_m[treino])
    erros_m.append(data_df['m'][i] - np.exp(m_m.predict(X_m[~treino]))[0])

erro_k = np.sqrt(np.mean(np.square(erros_k)))
erro_a = np.sqrt(np.mean(np.square(erros_a)))
erro_m = np.sqrt(np.mean(np.square(erros_m)))

# -------------------------------------------------------------------------------------------------
# Dados geométricos das 2 novas molas fornecidas pelo professor
# -------------------------------------------------------------------------------------------------
novas_molas = pd.DataFrame([
    {'Amostra': 'Mola 1', 'h': 2.25, 't': 7.0, 'L': 27.5, 'n': 4, 'Ltot': 45.50, 'C': 123.75},
    {'Amostra': 'Mola 2', 'h': 1.60, 't': 5.0, 'L': 25.0, 'n': 6, 'Ltot': 39.06, 'C': 132.80},
])

# Previsões diretas de rigidez, ductilidade e massa
novas_molas['k_prev'] = np.exp(modelo_k.predict(np.log(novas_molas[vars_k])))
novas_molas['a_prev'] = modelo_a.predict(novas_molas[vars_a])
novas_molas['a_prev_%'] = novas_molas['a_prev'] * 100
novas_molas['m_prev'] = np.exp(modelo_m.predict(np.log(novas_molas[vars_k])))

# Identifica a mola ensaiada mais próxima em (h, t, L, n) para referência
ensaios = data_df[vars_k]
faixa = ensaios.max() - ensaios.min()

ids_proximos = []
for _, linha in novas_molas.iterrows():
    dist = np.sqrt((((ensaios - linha[vars_k].astype(float)) / faixa) ** 2).sum(axis=1))
    ids_proximos.append(int(data_df.loc[dist.idxmin(), 'Id']))
novas_molas['Id_ref'] = ids_proximos

# -------------------------------------------------------------------------------------------------
# Apresentação dos resultados no terminal
# -------------------------------------------------------------------------------------------------
print("=" * 85)
print("              PREVISÃO DE RIGIDEZ E DUCTILIDADE DAS 2 NOVAS MOLAS")
print("=" * 85)
print(f"Modelo Rigidez    : R² treino = {R2_k:.4f} | erro LOO = ±{erro_k:.4f} kgf/mm")
print(f"Modelo Dutilidade : R² treino = {R2_a:.4f} | erro LOO = ±{erro_a * 100:.1f} p.p.")
print(f"Modelo Massa      : R² treino = {R2_m:.4f} | erro LOO = ±{erro_m:.2f} g")
print("-" * 85)

cols = ['Amostra', 'h', 't', 'L', 'n', 'Ltot', 'C', 'k_prev', 'a_prev_%', 'm_prev', 'Id_ref']
print(novas_molas[cols].to_string(index=False))

print("\nResumo detalhado:")
for _, r in novas_molas.iterrows():
    nota = " (extrapolação em n = 6; base vai de 3 a 5)" if r['n'] > 5 else " (interpolação dentro da base)"
    print(f"  {r['Amostra']}{nota}:")
    print(f"    Rigidez prevista (k)    : {r['k_prev']:.4f} ± {erro_k:.4f} kgf/mm")
    print(f"    Ductilidade prevista (a): {r['a_prev_%']:.1f} ± {erro_a * 100:.1f} %")
    print(f"    Massa estimada (m)      : {r['m_prev']:.1f} ± {erro_m:.1f} g")
    print(f"    Mola mais parecida      : Id {int(r['Id_ref'])}")

# -------------------------------------------------------------------------------------------------
# Gráfico: Base Experimental x Previsão das 2 Novas Molas (Rigidez x Ductilidade)
# -------------------------------------------------------------------------------------------------
os.makedirs("graficos_validacao", exist_ok=True)
sb.set_theme(style="whitegrid", font_scale=1.05)

plt.figure(figsize=(8.5, 5.5))
plt.scatter(data_df['rigidez'], data_df['dutilidade'] * 100,
            color='#94a3b8', s=80, edgecolor='#1e293b', linewidth=1.0,
            label='Base histórica (15 molas)', zorder=3)

for _, row in data_df.iterrows():
    plt.annotate(f"{int(row['Id'])}", (row['rigidez'], row['dutilidade'] * 100),
                 textcoords="offset points", xytext=(5, 4), fontsize=8, color='#334155')

estilos = [
    {'marker': '*', 's': 280, 'color': '#2563eb', 'xytext': (20, -28), 'box': '#eff6ff', 'edge': '#93c5fd', 'txt': '#1e3a8a'},
    {'marker': 'D', 's': 130, 'color': '#dc2626', 'xytext': (22, 18),  'box': '#fef2f2', 'edge': '#fca5a5', 'txt': '#991b1b'},
]

for idx, (_, r) in enumerate(novas_molas.iterrows()):
    est = estilos[idx]
    lbl = f"{r['Amostra']} (k = {r['k_prev']:.4f} kgf/mm; a = {r['a_prev_%']:.1f}%)"
    plt.errorbar(r['k_prev'], r['a_prev_%'], xerr=erro_k, yerr=erro_a * 100,
                 fmt='none', ecolor=est['color'], elinewidth=1.4, capsize=4, alpha=0.85, zorder=4)
    plt.scatter(r['k_prev'], r['a_prev_%'], marker=est['marker'], s=est['s'],
                color=est['color'], edgecolor='black', linewidth=1.0, label=lbl, zorder=5)
    plt.annotate(
        f"{r['Amostra']}\n({r['k_prev']:.4f} kgf/mm; {r['a_prev_%']:.1f}%)",
        xy=(r['k_prev'], r['a_prev_%']),
        xytext=est['xytext'], textcoords='offset points',
        fontsize=8.5, fontweight='bold', color=est['txt'],
        bbox=dict(boxstyle='round,pad=0.3', facecolor=est['box'], edgecolor=est['edge'], alpha=0.95),
        arrowprops=dict(arrowstyle='->', color=est['color'], lw=1.2),
        zorder=6
    )

plt.title("Previsão das Novas Molas × Base Experimental (Rigidez × Ductilidade)", fontweight='bold', pad=12)
plt.xlabel("Rigidez (kgf/mm)")
plt.ylabel("Ductilidade (%)")
plt.xlim(-0.005, 0.215)
plt.ylim(10, 105)
plt.legend(loc='upper right', fontsize=8.5, framealpha=0.95)
plt.tight_layout()
plt.savefig("graficos_validacao/previsao_novas_molas.png", dpi=150)
plt.show()
