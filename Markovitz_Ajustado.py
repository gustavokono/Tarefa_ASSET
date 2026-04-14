import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from scipy.optimize import minimize
import matplotlib.ticker as mtick
import datetime as dt

inicio = dt.date(2015, 1, 1)
final = dt.date(2026, 1, 31)

Lista_acoes = ["PETR4.SA", "VALE3.SA", "BBAS3.SA", "ALUP11.SA", "WEGE3.SA"]  # Exemplo de ações brasileiras
# Lista_acoes = ["ALUP11.SA", "BBAS3.SA", "BBSE3.SA", "NEOE3.SA", "PRIO3.SA"]

precos = yf.download(Lista_acoes, start=inicio, end=final)
print(precos.head())  # Para ver o que está retornando
precos = precos['Close']

retornos = precos.pct_change().apply(lambda x: np.log(1+x)).dropna()
media_retornos = retornos.mean()
matriz_cov = retornos.cov()
media_retornos

numero_carteiras = 100000
vetor_retornos_esperados = np.zeros(numero_carteiras)
vetor_volatilidade_esperada = np.zeros(numero_carteiras)
vetor_sharpe = np.zeros(numero_carteiras)
tabela_pesos = np.zeros((numero_carteiras,len(Lista_acoes)))

for k in range(numero_carteiras):
  pesos = np.random.random(len(Lista_acoes))
  pesos = pesos/np.sum(pesos)
  tabela_pesos[k,:] = pesos

  vetor_retornos_esperados[k] = np.sum(media_retornos * pesos * 252)
  vetor_volatilidade_esperada[k] = np.sqrt(np.dot(pesos.T, np.dot(matriz_cov*252, pesos)))

  vetor_sharpe[k] = vetor_retornos_esperados[k]/vetor_volatilidade_esperada[k]
# Definindo os pesos fixos fornecidos
pesos_fixos = np.array([0.2908373, 0.00497201, 0.1288167, 0.15566174, 0.41971225])
retorno_fixo = np.sum(media_retornos * pesos_fixos * 252)
vol_fixa = np.sqrt(np.dot(pesos_fixos.T, np.dot(matriz_cov*252, pesos_fixos)))
sharpe_fixo = retorno_fixo / vol_fixa
retorno_arit_fixo = np.exp(retorno_fixo) - 1
indice_sharpe_maximo = vetor_sharpe.argmax()
tabela_pesos[indice_sharpe_maximo]

tabela_retornos_esperados_arit = np.exp(vetor_retornos_esperados) - 1
tabela_retornos_esperados_arit

eixo_y_fronteira_eficiente = np.linspace(tabela_retornos_esperados_arit.min(),
                                         tabela_retornos_esperados_arit.max(), 50)
def pegando_retorno(peso_teste):
  peso_teste = np.array(peso_teste)
  retorno = np.sum(media_retornos * peso_teste) *252
  retorno = np.exp(retorno)-1

  return retorno

def checando_soma_pesos(peso_teste):
  return np.sum(peso_teste)-1

def pegando_vol(peso_teste):
  peso_teste = np.array(peso_teste)
  vol = np.sqrt(np.dot(peso_teste.T, np.dot(matriz_cov*252, peso_teste)))

  return vol

peso_inicial = [1/len(Lista_acoes)] * len(Lista_acoes)
limites = ((0.1, 0.4),  # NVDA entre 10% e 40%
           (0.05, 0.3), # MSFT entre 5% e 30%
           (0.0, 0.3),  # AMZN entre 0% e 30%
           (0.05, 0.35),# TSM entre 5% e 35%
           (0.1, 0.25)) # BRK-B entre 10% e 25%
eixo_x_fronteira_eficiente = []

fig, ax = plt.subplots()
for retorno_possivel in eixo_y_fronteira_eficiente:

  restricoes = ({'type': 'eq', 'fun':checando_soma_pesos},
                {'type':'eq','fun': lambda w: pegando_retorno(w)- retorno_possivel})

  result = minimize(pegando_vol, peso_inicial, method='SLSQP', bounds=limites,
                    constraints=restricoes)
  eixo_x_fronteira_eficiente.append(result['fun'])

ax.scatter(vetor_volatilidade_esperada, tabela_retornos_esperados_arit, c = vetor_sharpe)
plt.xlabel("Volatilidade esperada")
plt.ylabel("Retorno esperado")
ax.scatter(vetor_volatilidade_esperada[indice_sharpe_maximo],
           tabela_retornos_esperados_arit[indice_sharpe_maximo],c ="red", label="Sharpe Máximo")
ax.scatter(vol_fixa, retorno_arit_fixo, c="green", s=100, label="Pesos Fixos")
ax.plot(eixo_x_fronteira_eficiente, eixo_y_fronteira_eficiente)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
plt.legend()

plt.show()

print(tabela_pesos[indice_sharpe_maximo])