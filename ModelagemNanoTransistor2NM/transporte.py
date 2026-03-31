import numpy as np
from scipy import integrate

# Constantes Físicas (SI)
H = 6.62607015e-34       # Constante de Planck (J.s)
Q = 1.60217663e-19       # Carga elementar (C)
KB = 1.380649e-23        # Constante de Boltzmann (J/K)

class Transporte:
    """
    Classe para cálculo da corrente e transporte de portadores.
    Implementa o formalismo de Landauer-Büttiker.
    """
    def __init__(self, temperatura=300):
        self.T = temperatura
        self.kbT = KB * temperatura / Q # kBT em eV
        
    def fermi_dirac(self, E, E_f):
        """
        Distribuição de Fermi-Dirac em eV.
        """
        return 1.0 / (1.0 + np.exp((E - E_f) / (KB * self.T / Q)))

    def janela_energia(self, E_min, E_max, dE=0.001):
        """
        Gera a grade de energia para integração.
        """
        return np.arange(E_min, E_max, dE)

    def calcular_corrente(self, energias, transmitancias, Vgs, Vds, Ef_source):
        """
        Calcula I_d via integral de Landauer:
        I = (2q/h) * integral [T(E) * (fS - fD)] dE
        """
        Ef_drain = Ef_source - Vds
        
        fS = self.fermi_dirac(energias, Ef_source)
        fD = self.fermi_dirac(energias, Ef_drain)
        
        termo_integrando = transmitancias * (fS - fD)
        
        # I = (2q^2/h) * integral [T(E) * (fS - fD)] dE/q
        # dE está em eV. A integral de T(E)dE dá um valor em eV.
        # I = (2q/h) * integral T(E)(fS-fD) dE
        I_balistica = (2 * Q**2 / H) * integrate.simpson(termo_integrando, energias)
        
        return I_balistica

    def calcular_carga_total(self, energias, Gr_lista, Vgs, Vds, Ef_source):
        """
        Calcula a densidade de elétrons local ao longo do canal (Diagonal de G<).
        rho(x) = (1/2pi) * integral [A_S(E)fS(E) + A_D(E)fD(E)] dE
        """
        # Simplificação: Integral da densidade de estados ponderada pelas funções de Fermi
        # Realidade NEGF completa usaria G< = Gr Sigma< Ga
        pass

    def mobilidade_degradada(self, mu_0, E_trans):
        """
        Modelagem da degradação da mobilidade por campo transversal.
        mu = mu_0 / (1 + theta * (Vgs - Vth))
        """
        theta = 0.05 # Parâmetro empírico
        return mu_0 / (1.0 + theta * E_trans)
