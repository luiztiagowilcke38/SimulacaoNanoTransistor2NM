# Modelagem e Simulação de Nanotransistor GAA 2nm (NEGF / Poisson)

**Luiz Tiago Wilcke**  
**Pesquisa em Escala Atômica e Transporte Quântico**

Este ambiente de simulação foi desenvolvido para análise rigorosa de transporte quântico em dispositivos de 2nm com geometria Gate-All-Around (GAA). O motor de cálculo integra o formalismo de Non-Equilibrium Green's Functions (NEGF) com a solução autoconsistente das equações de Poisson para regime balístico.

## Modelo Físico e Equações

A base teórica repousa no acoplamento entre a carga quântica e o potencial eletrostático no canal.

### 1. Hamiltoniano de Massa Efetiva
A discretização do canal é feita em regime 1D, onde o parâmetro de acoplamento (hopping) $t$ é definido por:
$$t = \frac{\hbar^2}{2 m^* \Delta x^2}$$

A Função de Green retardada no domínio da energia incorpora as condições de contorno via auto-energias ($\Sigma_{S,D}$), permitindo o cálculo de estados fora do equilíbrio:
$$G^R(E) = \left[ (E + i\eta)I - H - \Sigma_S(E) - \Sigma_D(E) \right]^{-1}$$

### 2. Transporte e Densidade de Carga
A densidade local de elétrons $n(x)$ advém da diagonal da função de Green "menor" ($G^<$):
$$n(x) = \frac{1}{2\pi} \int \text{diag}\left[ G^R (\Gamma_S f_S + \Gamma_D f_D) (G^R)^\dagger \right] dE$$

### 3. Controle Eletrostático (Poisson 1D)
O controle do gate cilíndrico é modelado através da equação de Poisson para GAA, utilizando o comprimento natural $\lambda$ como parâmetro de blindagem:
$$\frac{d^2\phi}{dx^2} - \frac{\phi - V_G}{\lambda^2} = -\frac{q \cdot n(x)}{\epsilon_{si}}$$

## Organização do Projeto

*   `fisica.py`: Operadores de Hamilton, NEGF ($G^R, G^<$) e auto-energias.
*   `eletrostatica.py`: Solução de Poisson e extração de métricas (DIBL, SS).
*   `transporte.py`: Integral de Landauer-Büttiker e estatística de Fermi.
*   `termica.py`: Análise térmica via dissipação Joule e Fourier.
*   `graficos.py`: Visualização (IdVds, IdVgs, DOS, Potencial).
*   `principal.py`: Orquestração global e loop de convergência.

## Execução

Para iniciar o processamento:
```bash
python3 principal.py
```

Os resultados consolidados serão gravados em `resultados_2nm.txt`.
