# Validação Experimental da Nova Mola Nosag (Previsão x Resultado na Kratos)
# Compara as metas do projeto (k = 0.0700 kgf/mm, a = 20 %) com:
#   - Previsões dos modelos de Regressão Linear Multivariável (nominal h=3.0 e medido h=3.3)
#   - Resultados reais obtidos no ensaio de tração da máquina Kratos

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
# Entrada de dados da planilha (base histórica com 15 molas)
# -------------------------------------------------------------------------------------------------
data_df = pd.read_excel("Springs.xlsx", sheet_name="Página1", header=0, usecols="A:J", nrows=15)

# -------------------------------------------------------------------------------------------------
# Ajuste dos modelos de Regressão Linear Multivariável
# -------------------------------------------------------------------------------------------------
# Modelo 1 - Rigidez (modelo de potência em h, t, L, n linearizado via log)
vars_k = ['h', 't', 'L', 'n']
X_k = np.log(data_df[vars_k])
Y_k = np.log(data_df['rigidez'])

modelo_k = skmodel.LinearRegression()
modelo_k.fit(X_k, Y_k)

data_df['k_prev'] = np.exp(modelo_k.predict(X_k))
R2_k = skmetrics.r2_score(data_df['rigidez'], data_df['k_prev'])

# Modelo 2 - Dutilidade (modelo linear em h, L)
vars_a = ['h', 'L']
X_a = data_df[vars_a]
Y_a = data_df['dutilidade']

modelo_a = skmodel.LinearRegression()
modelo_a.fit(X_a, Y_a)

data_df['a_prev'] = modelo_a.predict(X_a)
R2_a = skmetrics.r2_score(Y_a, data_df['a_prev'])

# Modelos geométricos derivados (C e Ltot)
X_C = (data_df['n'] * data_df['h']).to_frame('n_h')
modelo_C = skmodel.LinearRegression(fit_intercept=False).fit(X_C, data_df['C'])

modelo_Ltot = skmodel.LinearRegression().fit(data_df[['L', 'h']], data_df['Ltot'])

# Validação cruzada Leave-One-Out (LOO)
erros_k_loo, erros_a_loo = [], []
for i in range(len(data_df)):
    treino = data_df.index != i

    m_k = skmodel.LinearRegression().fit(X_k[treino], Y_k[treino])
    erros_k_loo.append(data_df['rigidez'][i] - np.exp(m_k.predict(X_k[~treino]))[0])

    m_a = skmodel.LinearRegression().fit(X_a[treino], Y_a[treino])
    erros_a_loo.append(data_df['dutilidade'][i] - m_a.predict(X_a[~treino])[0])

erro_k = np.sqrt(np.mean(np.square(erros_k_loo)))
erro_a = np.sqrt(np.mean(np.square(erros_a_loo)))

# Erro local de dutilidade na faixa de fios espessos (h >= 2.9 mm)
residuos_local = data_df.loc[data_df['h'] >= 2.9, 'dutilidade'] - data_df.loc[data_df['h'] >= 2.9, 'a_prev']
erro_a_local = np.sqrt(np.mean(np.square(residuos_local)))

# -------------------------------------------------------------------------------------------------
# Dados da nova mola e registro experimental da máquina de tração Kratos
# -------------------------------------------------------------------------------------------------
k_alvo = 0.0700   # kgf/mm
a_alvo = 0.20     # 20 %

# Geometria nominal definida no projeto e geometria real medida após impressão
mola_nominal = pd.DataFrame([{'h': 3.0, 't': 4.0, 'L': 15.5, 'n': 3}])
mola_medida = pd.DataFrame([{'h': 3.3, 't': 4.0, 'L': 15.5, 'n': 3}])
Ltot_real = 39.15
C_real = 123.0
m_real = 6.0

# Previsões dos modelos para ambas as dimensões (nominal e medida)
k_prev_nom = np.exp(modelo_k.predict(np.log(mola_nominal[vars_k])))[0]
a_prev_nom = modelo_a.predict(mola_nominal[vars_a])[0]
C_prev_nom = modelo_C.predict((mola_nominal['n'] * mola_nominal['h']).to_frame('n_h'))[0]
Ltot_prev_nom = modelo_Ltot.predict(mola_nominal[['L', 'h']])[0]

k_prev_med = np.exp(modelo_k.predict(np.log(mola_medida[vars_k])))[0]
a_prev_med = modelo_a.predict(mola_medida[vars_a])[0]
C_prev_med = modelo_C.predict((mola_medida['n'] * mola_medida['h']).to_frame('n_h'))[0]
Ltot_prev_med = modelo_Ltot.predict(mola_medida[['L', 'h']])[0]

# Dados registrados na máquina Kratos (cargas convertidas de gf para kgf)
# Último ponto (2.120 kgf, 29.04 mm) corresponde ao início da plastificação
F_kgf = np.array([0.200, 0.400, 0.600, 1.000, 2.120])
dx_mm = np.array([2.70, 5.26, 7.98, 13.60, 29.04])

k_pontos = F_kgf / dx_mm
k_real_media = np.mean(k_pontos)
k_real_std = np.std(k_pontos, ddof=1)

reg_kratos = skmodel.LinearRegression().fit(dx_mm.reshape(-1, 1), F_kgf)
k_real_linear = reg_kratos.coef_[0]
b_kratos = reg_kratos.intercept_
R2_kratos = skmetrics.r2_score(F_kgf, reg_kratos.predict(dx_mm.reshape(-1, 1)))

a_real = dx_mm[-1] / C_real  # deformação relativa no início da plastificação

# -------------------------------------------------------------------------------------------------
# Apresentação da tabela comparativa no terminal
# -------------------------------------------------------------------------------------------------
tabela_comparativa = pd.DataFrame([
    {
        'Cenário': 'Alvo do projeto',
        'k (kgf/mm)': k_alvo,
        'Erro k vs Alvo (%)': 0.0,
        'Ductilidade (%)': a_alvo * 100,
        'Diff a vs Alvo (p.p.)': 0.0,
        'Ltot (mm)': np.nan,
        'C (mm)': np.nan,
    },
    {
        'Cenário': 'Previsto Nominal (h=3.0)',
        'k (kgf/mm)': k_prev_nom,
        'Erro k vs Alvo (%)': 100 * (k_prev_nom - k_alvo) / k_alvo,
        'Ductilidade (%)': a_prev_nom * 100,
        'Diff a vs Alvo (p.p.)': (a_prev_nom - a_alvo) * 100,
        'Ltot (mm)': Ltot_prev_nom,
        'C (mm)': C_prev_nom,
    },
    {
        'Cenário': 'Previsto Medido (h=3.3)',
        'k (kgf/mm)': k_prev_med,
        'Erro k vs Alvo (%)': 100 * (k_prev_med - k_alvo) / k_alvo,
        'Ductilidade (%)': a_prev_med * 100,
        'Diff a vs Alvo (p.p.)': (a_prev_med - a_alvo) * 100,
        'Ltot (mm)': Ltot_prev_med,
        'C (mm)': C_prev_med,
    },
    {
        'Cenário': 'Real Kratos (reta F x dx)',
        'k (kgf/mm)': k_real_linear,
        'Erro k vs Alvo (%)': 100 * (k_real_linear - k_alvo) / k_alvo,
        'Ductilidade (%)': a_real * 100,
        'Diff a vs Alvo (p.p.)': (a_real - a_alvo) * 100,
        'Ltot (mm)': Ltot_real,
        'C (mm)': C_real,
    },
    {
        'Cenário': 'Real Kratos (média 5 pts)',
        'k (kgf/mm)': k_real_media,
        'Erro k vs Alvo (%)': 100 * (k_real_media - k_alvo) / k_alvo,
        'Ductilidade (%)': a_real * 100,
        'Diff a vs Alvo (p.p.)': (a_real - a_alvo) * 100,
        'Ltot (mm)': Ltot_real,
        'C (mm)': C_real,
    },
])

print("=" * 90)
print("          VALIDAÇÃO EXPERIMENTAL: ALVO x PREVISÃO x REAL (MÁQUINA KRATOS)")
print("=" * 90)
print(tabela_comparativa.to_string(index=False))
print("-" * 90)
print(f"Rigidez Kratos (reta)  : {k_real_linear:.4f} kgf/mm (R² = {R2_kratos:.4f})")
print(f"Rigidez Kratos (média) : {k_real_media:.4f} ± {k_real_std:.4f} kgf/mm")
print(f"Erro Real (reta)  vs Previsto Nominal : {100 * (k_real_linear - k_prev_nom) / k_prev_nom:+.2f} %")
print(f"Erro Real (média) vs Previsto Nominal : {100 * (k_real_media - k_prev_nom) / k_prev_nom:+.2f} %")
print(f"Erro Real (média) vs Previsto Medido  : {100 * (k_real_media - k_prev_med) / k_prev_med:+.2f} %")
print(f"Ductilidade Real (plastificação)      : {a_real * 100:.2f} % "
      f"(diff vs nominal: {(a_real - a_prev_nom) * 100:+.2f} p.p. | "
      f"diff vs medido: {(a_real - a_prev_med) * 100:+.2f} p.p.)")

# -------------------------------------------------------------------------------------------------
# Geração e salvamento dos gráficos (padrão sóbrio acadêmico em 300 DPI)
# -------------------------------------------------------------------------------------------------
pasta_saida = "graficos_validacao"
os.makedirs(pasta_saida, exist_ok=True)

sb.set_theme(style="whitegrid", font_scale=1.05)
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8

# Gráfico 1: Curva Carga x Alongamento (Kratos)
x_linha = np.linspace(0, 31.0, 200)
F_reta = k_real_linear * x_linha + b_kratos
F_meta = k_alvo * x_linha

plt.figure(figsize=(7.5, 5))
plt.plot(x_linha, F_meta, linestyle=":", color="#64748b", linewidth=1.8,
         label="Referência alvo (k = 0,0700 kgf/mm)", zorder=1)
plt.plot(x_linha, F_reta, linestyle="--", color="#2563eb", linewidth=2.0,
         label=f"Regressão linear (F = {k_real_linear:.4f}·Δx + {b_kratos:.4f}; R² = {R2_kratos:.4f})", zorder=2)
plt.scatter(dx_mm[:4], F_kgf[:4], color="#1e3a8a", edgecolor="black", s=80,
            label="Regime elástico linear (Kratos)", zorder=4)
plt.scatter([dx_mm[-1]], [F_kgf[-1]], color="#dc2626", edgecolor="black", marker="D", s=95,
            label="Início da plastificação", zorder=5)
plt.annotate(
    "Início da plastificação\n(29,04 mm; 2,120 kgf)",
    xy=(dx_mm[-1], F_kgf[-1]),
    xytext=(16.0, 2.02),
    fontsize=9,
    color="#991b1b",
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2, shrinkA=2, shrinkB=6),
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#fecaca", alpha=0.92),
)
plt.title("Ensaio na Máquina Kratos: Carga × Alongamento", fontweight="bold", pad=12)
plt.xlabel("Alongamento Δx (mm)")
plt.ylabel("Carga F (kgf)")
plt.xlim(0, 32)
plt.ylim(0, 2.45)
plt.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig(os.path.join(pasta_saida, "01_curva_kratos_carga_alongamento.png"), dpi=300, bbox_inches="tight")
plt.show()

# Gráfico 2: Dispersão Previsão x Resultado - Rigidez
lim_k = max(data_df['rigidez'].max(), data_df['k_prev'].max()) * 1.1
offsets_k = {
    1: (7, -6),
    2: (9, 5),
    4: (-15, 7),
    43: (6, -8),
    48: (-22, -4),
    64: (8, -8),
    82: (-18, 8),
    94: (6, -10),
    101: (-24, 6),
    105: (-24, 5),
    107: (-24, -10),
    111: (-20, 7),
    112: (-22, 6),
    113: (7, -6),
    122: (8, -4),
}

plt.figure(figsize=(7.5, 5.5))
plt.plot([0, lim_k], [0, lim_k], linestyle="--", color="#64748b", linewidth=1.6,
         label="Previsão perfeita (y = x)", zorder=1)
plt.scatter(data_df['k_prev'], data_df['rigidez'], color="#94a3b8", edgecolor="black", s=75,
            label=f"Base histórica (N = 15, R² = {R2_k:.4f})", zorder=3)

for _, linha in data_df.iterrows():
    id_mola = int(linha['Id'])
    dx_txt, dy_txt = offsets_k.get(id_mola, (5, 4))
    plt.annotate(str(id_mola), (linha['k_prev'], linha['rigidez']),
                 textcoords="offset points", xytext=(dx_txt, dy_txt), fontsize=8, color="#334155")

# Efeito do desvio dimensional (h = 3.0 -> 3.3 mm) na nova mola
plt.plot([k_prev_nom, k_prev_med], [k_real_media, k_real_media], linestyle=":", color="#1e3a8a",
         linewidth=1.8, zorder=4)
plt.scatter([k_prev_nom], [k_real_media], color="#1e3a8a", edgecolor="black", s=115,
            label="Nova mola: Prev. Nominal (h=3,0) × Real", zorder=5)
plt.scatter([k_prev_med], [k_real_media], color="#2563eb", edgecolor="black", marker="s", s=95,
            label="Nova mola: Prev. Medido (h=3,3) × Real", zorder=5)
plt.scatter([k_alvo], [k_alvo], marker="*", s=320, color="#dc2626", edgecolor="black",
            label="Alvo (0,0700 kgf/mm)", zorder=6)

plt.annotate("h=3,0 → 3,3 mm", xy=((k_prev_nom + k_prev_med) / 2, k_real_media),
             xytext=(-30, 14), textcoords="offset points", fontsize=8.5, color="#1e3a8a", fontweight="bold")

plt.title("Rigidez: Previsão do Modelo × Resultado Experimental", fontweight="bold", pad=12)
plt.xlabel("Rigidez Prevista (kgf/mm)")
plt.ylabel("Rigidez Real (kgf/mm)")
plt.xlim(0, lim_k)
plt.ylim(0, lim_k)
plt.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig(os.path.join(pasta_saida, "02_previsao_vs_resultado_rigidez.png"), dpi=300, bbox_inches="tight")
plt.show()

# Gráfico 3: Dispersão Previsão x Resultado - Ductilidade
offsets_a = {
    1: (6, 4),
    2: (-16, 5),
    4: (7, 4),
    43: (6, 4),
    48: (-20, -8),
    64: (-18, -10),
    82: (-10, -13),
    94: (6, -8),
    101: (-12, -15),
    105: (-10, -14),
    107: (7, -8),
    111: (7, -8),
    112: (7, 4),
    113: (6, -6),
    122: (6, 4),
}

plt.figure(figsize=(7.5, 5.5))
plt.plot([0, 105], [0, 105], linestyle="--", color="#64748b", linewidth=1.6,
         label="Previsão perfeita (y = x)", zorder=1)
plt.scatter(data_df['a_prev'] * 100, data_df['dutilidade'] * 100, color="#94a3b8", edgecolor="black", s=75,
            label=f"Base histórica (N = 15, R² = {R2_a:.4f})", zorder=3)

for _, linha in data_df.iterrows():
    id_mola = int(linha['Id'])
    dx_txt, dy_txt = offsets_a.get(id_mola, (5, 4))
    plt.annotate(str(id_mola), (linha['a_prev'] * 100, linha['dutilidade'] * 100),
                 textcoords="offset points", xytext=(dx_txt, dy_txt), fontsize=8, color="#334155")

plt.plot([a_prev_med * 100, a_prev_nom * 100], [a_real * 100, a_real * 100], linestyle=":", color="#1e3a8a",
         linewidth=1.8, zorder=4)
plt.scatter([a_prev_nom * 100], [a_real * 100], color="#1e3a8a", edgecolor="black", s=115,
            label="Nova mola: Prev. Nominal (h=3,0) × Real", zorder=5)
plt.scatter([a_prev_med * 100], [a_real * 100], color="#2563eb", edgecolor="black", marker="s", s=95,
            label="Nova mola: Prev. Medido (h=3,3) × Real", zorder=5)
plt.scatter([a_alvo * 100], [a_alvo * 100], marker="*", s=320, color="#dc2626", edgecolor="black",
            label="Alvo (20,0 %)", zorder=6)

plt.title("Ductilidade: Previsão do Modelo × Resultado Experimental", fontweight="bold", pad=12)
plt.xlabel("Ductilidade Prevista (%)")
plt.ylabel("Ductilidade Real (%)")
plt.xlim(10, 105)
plt.ylim(10, 105)
plt.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.95)
plt.tight_layout()
plt.savefig(os.path.join(pasta_saida, "03_previsao_vs_resultado_ductilidade.png"), dpi=300, bbox_inches="tight")
plt.show()

# Gráfico 4: Comparativo em barras (Alvo x Previsto x Real) para Rigidez e Ductilidade
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

# Subplot 1: Rigidez
ax1 = axes[0]
rotulos_k = ["Alvo", "Prev.\n(h=3,0)", "Prev.\n(h=3,3)", "Kratos\n(reta)", "Kratos\n(média)"]
valores_k = [k_alvo, k_prev_nom, k_prev_med, k_real_linear, k_real_media]
erros_bar_k = [0.0, erro_k, erro_k, 0.0, k_real_std]
cores_k = ["#94a3b8", "#64748b", "#475569", "#2563eb", "#1e3a8a"]

pos_k = np.arange(len(rotulos_k))
ax1.bar(pos_k, valores_k, width=0.55, color=cores_k, edgecolor="#1e293b", linewidth=0.8, zorder=3)
for idx, err in enumerate(erros_bar_k):
    if err > 0:
        ax1.errorbar(pos_k[idx], valores_k[idx], yerr=err, fmt="none", ecolor="#0f172a",
                     elinewidth=1.2, capsize=4, zorder=4)
ax1.axhline(k_alvo, linestyle="--", color="#dc2626", linewidth=1.3, zorder=2, label="Alvo (0,0700 kgf/mm)")
for idx, (v, err) in enumerate(zip(valores_k, erros_bar_k)):
    ax1.text(pos_k[idx], v + err + 0.0022, f"{v:.4f}".replace(".", ","),
             ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0f172a")

ax1.set_title("(a) Rigidez: Alvo × Previsão × Resultado", fontweight="bold", pad=10)
ax1.set_ylabel("Rigidez k (kgf/mm)")
ax1.set_xticks(pos_k)
ax1.set_xticklabels(rotulos_k)
ax1.set_ylim(0, 0.098)
ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", framealpha=0.95)

# Subplot 2: Ductilidade
ax2 = axes[1]
rotulos_a = ["Alvo", "Prev.\n(h=3,0)", "Prev.\n(h=3,3)", "Kratos\n(real)"]
valores_a = [a_alvo * 100, a_prev_nom * 100, a_prev_med * 100, a_real * 100]
erros_bar_a = [0.0, erro_a_local * 100, erro_a_local * 100, 0.0]
cores_a = ["#94a3b8", "#64748b", "#475569", "#1e3a8a"]

pos_a = np.arange(len(rotulos_a))
ax2.bar(pos_a, valores_a, width=0.52, color=cores_a, edgecolor="#1e293b", linewidth=0.8, zorder=3)
legenda_erro = False
for idx, err in enumerate(erros_bar_a):
    if err > 0:
        lbl = f"±{erro_a_local * 100:.1f} p.p. (RMSE local h≥2,9 mm)" if not legenda_erro else None
        legenda_erro = True
        ax2.errorbar(pos_a[idx], valores_a[idx], yerr=err, fmt="none", ecolor="#0f172a",
                     elinewidth=1.2, capsize=4, zorder=4, label=lbl)
ax2.axhline(a_alvo * 100, linestyle="--", color="#dc2626", linewidth=1.3, zorder=2, label="Alvo (20,0 %)")
for idx, (v, err) in enumerate(zip(valores_a, erros_bar_a)):
    ax2.text(pos_a[idx], v + err + 0.9, f"{v:.1f}%".replace(".", ","),
             ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#0f172a")

ax2.set_title("(b) Ductilidade: Alvo × Previsão × Resultado", fontweight="bold", pad=10)
ax2.set_ylabel("Ductilidade a (%)")
ax2.set_xticks(pos_a)
ax2.set_xticklabels(rotulos_a)
ax2.set_ylim(0, 41)
ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.95)

plt.tight_layout(w_pad=2.0)
plt.savefig(os.path.join(pasta_saida, "04_comparativo_alvo_previsto_real.png"), dpi=300, bbox_inches="tight")
plt.show()
